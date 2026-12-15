"""Forecasting model: trend / residual LSTM encoder-decoder with an FHR head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def moving_average(x, window_size=15):
    """Centred moving average along time with replicate padding. x: (B, T, D)."""
    B, T, D = x.shape

    # Validate / adjust the window size
    if window_size < 1:
        raise ValueError("window_size must be at least 1")
    if window_size > T:
        window_size = T
    if window_size % 2 == 0:
        window_size += 1

    padding = window_size // 2

    # (B, T, D) -> (B, D, T) for conv1d
    x_t = x.permute(0, 2, 1)  # (B, D, T)

    # Replicate padding (repeat the edge value on both sides)
    x_t_padded = F.pad(x_t, pad=(padding, padding), mode='replicate')  # (B, D, T + 2*padding)

    # (D, 1, window_size): the same kernel for each of the D channels
    kernel = torch.ones(D, 1, window_size, device=x.device) / window_size

    # conv1d (padding=0 because the input is already padded)
    trend = F.conv1d(x_t_padded, kernel, padding=0, groups=D)  # (B, D, T)

    # Back to (B, T, D)
    trend = trend.permute(0, 2, 1)
    return trend


class LSTMTrendResidualForecast(nn.Module):
    """Sequence-to-sequence forecaster of the 5 channels [HR(p-p), HR(v-v), SBP, DBP, MAP].

    Input : (B, 90, 5)  = 90 s observation window at 1 Hz
    Output: total_out   (B, 360, 5)  forecast of the next 360 s
            segmental_out (B, 60, 5) last 60 s of the forecast (= target window, 5-6 min ahead)
            pred_event  (B, 1)       FHR score on a 0-1 scale (multiplied by 100 downstream)
            CP_pred     (B, 360, 1)  horizon-wise scale used for the conformal prediction interval

    The input is split into a trend (15 s moving average) and a residual; each part has its own
    LSTM encoder-decoder. The decoder is rolled forward auto-regressively in 30 s steps.
    Layers marked "not used at inference" are kept so that the released checkpoint loads unchanged.
    """

    def __init__(self, input_dim=5, hidden_dim=128, num_layers=3, output_dim=5, dropout=0.1, step=30, pred_len=360):
        super(LSTMTrendResidualForecast, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.step = step
        self.pred_len = pred_len
        self.output_dim = output_dim

        # Trend branch
        self.encoder_trend = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.decoder_trend = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.projection_trend = nn.Linear(hidden_dim, output_dim)

        # Residual branch
        self.encoder_resid = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.decoder_resid = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True, dropout=dropout)
        self.projection_resid = nn.Linear(hidden_dim, output_dim)

        # Re-projection of (input + ground truth so far) to a decoder input; teacher forcing only (training)
        self.reproj_conv_trend = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=5, padding=2)
        self.reproj_pool_trend = nn.AdaptiveAvgPool1d(3*self.step)

        self.reproj_conv_resid = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=3, padding=1)
        self.reproj_pool_resid = nn.AdaptiveAvgPool1d(3*self.step)

        # not used at inference
        self.reproj_first_conv_trend = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=5, padding=2)
        self.reproj_first_pool_trend = nn.AdaptiveAvgPool1d(3*self.step)

        self.reproj_first_conv_resid = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=3, padding=1)
        self.reproj_first_pool_resid = nn.AdaptiveAvgPool1d(3*self.step)

        # Output convolution of each 30 s decoder step (the *_pool_* layers are not used at inference)
        self.compre_conv_trend = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=3, padding=1)
        self.compre_pool_trend = nn.Conv1d(input_dim, input_dim, kernel_size=3, stride=3, padding=1)

        self.compre_cp_conv_trend = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=3, padding=1)
        self.compre_cp_pool_trend = nn.Conv1d(input_dim, input_dim, kernel_size=3, stride=3, padding=1)

        self.compre_conv_resid = nn.Conv1d(in_channels=input_dim, out_channels=input_dim, kernel_size=3, padding=1)
        self.compre_pool_resid = nn.Conv1d(input_dim, input_dim, kernel_size=3, stride=3, padding=1)

        # FHR score: sigmoid of the distance between the forecast MAP and 65 mmHg
        self.classification_threshold = 65.0
        self.classification_scale = nn.Parameter(torch.tensor(1.0))

        # Scale branch for the conformal prediction interval
        self.cp_encoder = nn.LSTM(input_size=input_dim, hidden_size=64, num_layers=1, batch_first=True)
        self.cp_head = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, pred_len))


    def forward(self, x, y_gt=None, teacher_forcing=False):

        x = x[:, -90:, :]  # Use only the last 90 steps

        trend = moving_average(x, window_size=15)
        residual = x - trend

        # ===== Scale branch (conformal prediction) =====
        _, (h_cp, _) = self.cp_encoder(residual.detach())             # (1, B, 64)
        CP_pred = F.softplus(self.cp_head(h_cp[-1])).unsqueeze(-1)     # (B, 360, 1)

        # First decoder input: the last `step` seconds of the observation window
        y_t_trend = trend[:,-self.step:,:]
        y_t_resid = residual[:,-self.step:,:]

        # Encode the whole observation window; (h, c) initialise the decoders
        _, (h_trend, c_trend) = self.encoder_trend(trend)
        _, (h_resid, c_resid) = self.encoder_resid(residual)

        preds_trend = []
        preds_resid = []

        for i in range(0, self.pred_len, self.step):
            if teacher_forcing and y_gt is not None:
                if i < self.step:
                    # First step: use the observation window
                    dec_input_trend = y_t_trend
                    dec_input_resid = y_t_resid
                else:
                    # 1) Observation window + ground truth so far: (B, 90+i+step, D)
                    full_seq = torch.cat([x, y_gt[:, :i+self.step, :]], dim=1)

                    # 2) Trend / residual decomposition
                    gt_trend_full = moving_average(full_seq, window_size=15)
                    gt_resid_full = full_seq - gt_trend_full

                    # 3) Decoder input of length 90
                    dec_input_trend = self._reproject_trend(gt_trend_full)
                    dec_input_resid = self._reproject_resid(gt_resid_full)
            else:
                # Auto-regressive: use the previously predicted step
                dec_input_trend = y_t_trend
                dec_input_resid = y_t_resid

            # Trend prediction ((h, c) are carried over to the next step)
            out_trend, (h_trend, c_trend) = self.decoder_trend(dec_input_trend, (h_trend, c_trend))
            proj_trend_out = self.projection_trend(out_trend)
            pred_trend = self._compress_trend(proj_trend_out)

            # Residual prediction
            out_resid, (h_resid, c_resid) = self.decoder_resid(dec_input_resid, (h_resid, c_resid))
            proj_resid_out = self.projection_resid(out_resid)
            pred_resid = self._compress_resid(proj_resid_out)

            preds_trend.append(pred_trend)
            preds_resid.append(pred_resid)

            # The step just predicted is decomposed again and becomes the next decoder input
            total_temp = pred_trend + pred_resid

            trend_temp = moving_average(total_temp, window_size = 5)
            residual_temp = total_temp - trend_temp

            y_t_trend = trend_temp
            y_t_resid = residual_temp

        trend_out = torch.cat(preds_trend, dim=1)  # (B, pred_len, D)
        resid_out = torch.cat(preds_resid, dim=1)

        total_out = trend_out + resid_out

        segmental_out = total_out[:,-60:]
        # Forecast MAP (last channel) in the target window = last 60 s of the forecast
        last_seq = total_out[:, -60:, -1]  # shape: [B, 60]

        # FHR score: per-second sigmoid, then the mean over the target window
        diff = last_seq - self.classification_threshold
        per_step_prob = -self.classification_scale * diff
        pred_event = torch.sigmoid(per_step_prob).mean(dim=1, keepdim=True)

        return total_out, segmental_out, pred_event, CP_pred


    def _reproject_trend(self, pred):
        y_input = pred.permute(0, 2, 1) # B, T, D -> B, D, T
        y_input = F.relu(self.reproj_conv_trend(y_input)) # conv1d : B, D, T
        y_input = self.reproj_pool_trend(y_input) # adaptive average pooling : B, D, 3*step
        return y_input.permute(0, 2, 1) # B, 3*step, D

    def _reproject_resid(self, pred):
        y_input = pred.permute(0, 2, 1)
        y_input = F.relu(self.reproj_conv_resid(y_input))
        y_input = self.reproj_pool_resid(y_input)
        return y_input.permute(0, 2, 1)

    def _compress_trend(self, pred):
        y_input = pred.permute(0, 2, 1) # B, step, D -> B, D, step
        y_input = F.relu(self.compre_conv_trend(y_input)) # conv1d : B, D, step
        return y_input.permute(0, 2, 1) # B, step, D

    def _compress_resid(self, pred):
        y_input = pred.permute(0, 2, 1)
        y_input = F.relu(self.compre_conv_resid(y_input))
        return y_input.permute(0, 2, 1)


def load_model(device="cpu"):
    """Model with the released weights, in evaluation mode."""
    model = LSTMTrendResidualForecast()
    model.load_state_dict(torch.load(C.WEIGHTS, map_location="cpu"))
    return model.to(device).float().eval()


def pick_device(name="auto"):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)
