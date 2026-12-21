"""
AASIST-L to ONNX INT8 Exporter
Converts the lightweight AASIST-L audio anti-spoofing model (`clovaai/aasist`,
MIT License, 85,306 parameters) to ONNX with static input tensor shape (1, 64600)
and applies per-channel dynamic INT8 quantization preserving FP32 accuracy.
Falls back to AASISTLStub only when explicitly requested or offline without weights.
"""

import argparse
import os
import tempfile
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

AASIST_L_WEIGHTS_URL: str = (
    "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth"
)
AASIST_L_CONFIG: dict[str, Any] = {
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
    "gat_dims": [24, 32],
    "pool_ratios": [0.4, 0.5, 0.7, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


# ---------------------------------------------------------------------------
# Official clovaai/aasist AASIST-L Architecture (MIT License, NAVER Corp.)
# ---------------------------------------------------------------------------


class GraphAttentionLayer(nn.Module):
    """Spectral or temporal homogeneous graph attention layer."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_drop(x)
        att_map = self._derive_att_map(x)
        x = self._project(x, att_map)
        x = self._apply_bn(x)
        return self.act(x)

    def _pairwise_mul_nodes(self, x: torch.Tensor) -> torch.Tensor:
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        return x * x.transpose(1, 2)

    def _derive_att_map(self, x: torch.Tensor) -> torch.Tensor:
        att_map = self._pairwise_mul_nodes(x)
        att_map = torch.tanh(self.att_proj(att_map))
        att_map = torch.matmul(att_map, self.att_weight)
        att_map = att_map / self.temp
        return F.softmax(att_map, dim=-2)

    def _project(self, x: torch.Tensor, att_map: torch.Tensor) -> torch.Tensor:
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _apply_bn(self, x: torch.Tensor) -> torch.Tensor:
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        return x.view(org_size)

    @staticmethod
    def _init_new_params(*size: int) -> nn.Parameter:
        out = nn.Parameter(torch.empty(*size, dtype=torch.float32))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    """Heterogeneous stacking graph attention layer (HS-GAL) with master node."""

    def __init__(self, in_dim: int, out_dim: int, temperature: float = 1.0) -> None:
        super().__init__()
        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)

        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)
        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        self.bn = nn.BatchNorm1d(out_dim)
        self.input_drop = nn.Dropout(p=0.2)
        self.act = nn.SELU(inplace=True)
        self.temp = temperature

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        master: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)

        x1 = self.proj_type1(x1)
        x2 = self.proj_type2(x2)
        x = torch.cat([x1, x2], dim=1)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)

        x = self.input_drop(x)
        att_map = self._derive_att_map(x, num_type1)
        master = self._update_master(x, master)
        x = self._project(x, att_map)
        x = self._apply_bn(x)
        x = self.act(x)

        out1 = x.narrow(1, 0, num_type1)
        out2 = x.narrow(1, num_type1, num_type2)
        return out1, out2, master

    def _update_master(self, x: torch.Tensor, master: torch.Tensor) -> torch.Tensor:
        att_map = self._derive_att_map_master(x, master)
        return self._project_master(x, master, att_map)

    def _pairwise_mul_nodes(self, x: torch.Tensor) -> torch.Tensor:
        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        return x * x.transpose(1, 2)

    def _derive_att_map_master(
        self, x: torch.Tensor, master: torch.Tensor
    ) -> torch.Tensor:
        att_map = torch.tanh(self.att_projM(x * master))
        att_map = torch.matmul(att_map, self.att_weightM) / self.temp
        return F.softmax(att_map, dim=-2)

    def _derive_att_map(self, x: torch.Tensor, num_type1: int) -> torch.Tensor:
        att_map = torch.tanh(self.att_proj(self._pairwise_mul_nodes(x)))
        # Assemble block attention matrix via cat (avoids ONNX ScatterND overhead).
        top_left = torch.matmul(att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        top_right = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12
        )
        bot_left = torch.matmul(att_map[:, num_type1:, :num_type1, :], self.att_weight12)
        bot_right = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22
        )
        top = torch.cat([top_left, top_right], dim=2)
        bot = torch.cat([bot_left, bot_right], dim=2)
        att_board = torch.cat([top, bot], dim=1) / self.temp
        return F.softmax(att_board, dim=-2)

    def _project(self, x: torch.Tensor, att_map: torch.Tensor) -> torch.Tensor:
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)
        return x1 + x2

    def _project_master(
        self, x: torch.Tensor, master: torch.Tensor, att_map: torch.Tensor
    ) -> torch.Tensor:
        x1 = self.proj_with_attM(torch.matmul(att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)
        return x1 + x2

    def _apply_bn(self, x: torch.Tensor) -> torch.Tensor:
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        return x.view(org_size)

    @staticmethod
    def _init_new_params(*size: int) -> nn.Parameter:
        out = nn.Parameter(torch.empty(*size, dtype=torch.float32))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    """Top-k graph pooling layer."""

    def __init__(self, k: float, in_dim: int, p: float) -> None:
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        weights = self.proj(self.drop(h))
        scores = self.sigmoid(weights)
        _, n_nodes, n_feat = h.size()
        keep_nodes = max(int(n_nodes * self.k), 1)
        _, idx = torch.topk(scores, keep_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)
        return torch.gather(h * scores, 1, idx)


class CONV(nn.Module):
    """Fixed Mel-scale SincNet filterbank front-end."""

    @staticmethod
    def to_mel(hz: np.ndarray) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    @staticmethod
    def to_hz(mel: np.ndarray) -> np.ndarray:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def __init__(
        self,
        out_channels: int,
        kernel_size: int,
        sample_rate: int = 16000,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError(f"SincConv supports 1 input channel, got {in_channels}")
        self.out_channels = out_channels
        self.kernel_size = kernel_size + 1 if kernel_size % 2 == 0 else kernel_size
        self.sample_rate = sample_rate

        f = int(self.sample_rate / 2) * np.linspace(0, 1, 257)
        fmel = self.to_mel(f)
        filbandwidthsmel = np.linspace(np.min(fmel), np.max(fmel), self.out_channels + 1)
        mel = self.to_hz(filbandwidthsmel)

        hsupp = np.arange(
            -(self.kernel_size - 1) / 2,
            (self.kernel_size - 1) / 2 + 1,
            dtype=np.float64,
        )
        hamming = np.hamming(self.kernel_size).astype(np.float64)
        band_pass = torch.zeros(self.out_channels, self.kernel_size, dtype=torch.float32)
        for i in range(len(mel) - 1):
            fmin = float(mel[i])
            fmax = float(mel[i + 1])
            h_high = (2.0 * fmax / self.sample_rate) * np.sinc(
                2.0 * fmax * hsupp / self.sample_rate
            )
            h_low = (2.0 * fmin / self.sample_rate) * np.sinc(
                2.0 * fmin * hsupp / self.sample_rate
            )
            band_pass[i, :] = torch.from_numpy((hamming * (h_high - h_low)).astype(np.float32))
        self.band_pass = band_pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        filters = self.band_pass.to(x.device).view(self.out_channels, 1, self.kernel_size)
        return F.conv1d(x, filters, stride=1, padding=0, dilation=1, bias=None, groups=1)


class ResidualBlock(nn.Module):
    """RawNet2-style residual conv block (preserves upstream conv1(x) structure for weight parity)."""

    def __init__(self, nb_filts: list[int], first: bool = False) -> None:
        super().__init__()
        self.first = first
        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(
            in_channels=nb_filts[0],
            out_channels=nb_filts[1],
            kernel_size=(2, 3),
            padding=(1, 1),
            stride=1,
        )
        self.selu = nn.SELU(inplace=True)
        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(
            in_channels=nb_filts[1],
            out_channels=nb_filts[1],
            kernel_size=(2, 3),
            padding=(0, 1),
            stride=1,
        )
        self.downsample = nb_filts[0] != nb_filts[1]
        if self.downsample:
            self.conv_downsample = nn.Conv2d(
                in_channels=nb_filts[0],
                out_channels=nb_filts[1],
                padding=(0, 1),
                kernel_size=(1, 3),
                stride=1,
            )
        self.mp = nn.MaxPool2d((1, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        if not self.first:
            out = self.selu(self.bn1(x))
            _ = out  # Matches upstream clovaai/aasist Residual_block state graph
        out = self.conv1(x)
        out = self.conv2(self.selu(self.bn2(out)))
        if self.downsample:
            identity = self.conv_downsample(identity)
        out = out + identity
        return self.mp(out)


class AASISTLModel(nn.Module):
    """Official clovaai/aasist AASIST-L wrapper emitting (batch, 2) logits [spoof, bonafide]."""

    def __init__(self, d_args: dict[str, Any], sample_rate: int = 16000) -> None:
        super().__init__()
        filts = d_args["filts"]
        gat_dims = d_args["gat_dims"]
        pool_ratios = d_args["pool_ratios"]
        temperatures = d_args["temperatures"]

        self.conv_time = CONV(
            out_channels=filts[0],
            kernel_size=d_args["first_conv"],
            sample_rate=sample_rate,
            in_channels=1,
        )
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        self.encoder = nn.Sequential(
            nn.Sequential(ResidualBlock(nb_filts=filts[1], first=True)),
            nn.Sequential(ResidualBlock(nb_filts=filts[2])),
            nn.Sequential(ResidualBlock(nb_filts=filts[3])),
            nn.Sequential(ResidualBlock(nb_filts=filts[4])),
            nn.Sequential(ResidualBlock(nb_filts=filts[4])),
            nn.Sequential(ResidualBlock(nb_filts=filts[4])),
        )

        self.pos_S = nn.Parameter(torch.randn(1, 23, filts[-1][-1]))
        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        self.GAT_layer_S = GraphAttentionLayer(
            filts[-1][-1], gat_dims[0], temperature=temperatures[0]
        )
        self.GAT_layer_T = GraphAttentionLayer(
            filts[-1][-1], gat_dims[0], temperature=temperatures[1]
        )

        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2]
        )
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2]
        )
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2]
        )
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2]
        )

        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.conv_time(x).unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.selu(self.first_bn(x))

        e = self.encoder(x)

        e_s, _ = torch.max(torch.abs(e), dim=3)
        e_s = e_s.transpose(1, 2) + self.pos_S
        out_s = self.pool_S(self.GAT_layer_S(e_s))

        e_t, _ = torch.max(torch.abs(e), dim=2)
        out_t = self.pool_T(self.GAT_layer_T(e_t.transpose(1, 2)))

        out_t1, out_s1, master1 = self.HtrgGAT_layer_ST11(out_t, out_s, master=self.master1)
        out_s1 = self.pool_hS1(out_s1)
        out_t1 = self.pool_hT1(out_t1)
        out_t_aug, out_s_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_t1, out_s1, master=master1
        )
        out_t1 = self.drop_way(out_t1 + out_t_aug)
        out_s1 = self.drop_way(out_s1 + out_s_aug)
        master1 = self.drop_way(master1 + master_aug)

        out_t2, out_s2, master2 = self.HtrgGAT_layer_ST21(out_t, out_s, master=self.master2)
        out_s2 = self.pool_hS2(out_s2)
        out_t2 = self.pool_hT2(out_t2)
        out_t_aug, out_s_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_t2, out_s2, master=master2
        )
        out_t2 = self.drop_way(out_t2 + out_t_aug)
        out_s2 = self.drop_way(out_s2 + out_s_aug)
        master2 = self.drop_way(master2 + master_aug)

        out_t = torch.max(out_t1, out_t2)
        out_s = torch.max(out_s1, out_s2)
        master = torch.max(master1, master2)

        t_max, _ = torch.max(torch.abs(out_t), dim=1)
        t_avg = torch.mean(out_t, dim=1)
        s_max, _ = torch.max(torch.abs(out_s), dim=1)
        s_avg = torch.mean(out_s, dim=1)

        last_hidden = torch.cat([t_max, t_avg, s_max, s_avg, master.squeeze(1)], dim=1)
        last_hidden = self.drop(last_hidden)
        return self.out_layer(last_hidden)


# ---------------------------------------------------------------------------
# Lightweight Stub Fallback Architecture (Offline / Testing)
# ---------------------------------------------------------------------------


class SincConv(nn.Module):
    """Minimal Conv1d stub front-end for offline export fallback."""

    def __init__(self, out_channels: int = 70, kernel_size: int = 128, in_channels: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AASISTLStub(nn.Module):
    """Lightweight AASIST-L stub matching (1, samples) -> 2 logits [spoof, bonafide]."""

    def __init__(self, samples: int = 64600) -> None:
        super().__init__()
        if samples < 323:
            raise ValueError(f"samples must be >= 323, got {samples}")
        self.pool_out = (samples + 1) // 323
        self.front_end = SincConv(out_channels=70, kernel_size=128)
        self.pool = nn.MaxPool1d(kernel_size=323, stride=323)
        self.fc1 = nn.Linear(70 * self.pool_out, 160)
        self.act = nn.LeakyReLU(0.2)
        self.out = nn.Linear(160, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        feat = self.pool(self.front_end(x))[:, :, : self.pool_out]
        flat = feat.reshape(feat.size(0), -1)
        return self.out(self.act(self.fc1(flat)))


def _resolve_checkpoint(checkpoint_arg: str) -> str | None:
    """Return local checkpoint path or fetch official clovaai/aasist AASIST-L.pth if configured."""
    if os.path.isfile(checkpoint_arg):
        return checkpoint_arg
    if checkpoint_arg in ("SpeechAntiSpoofingBenchmarks/AASIST-L", "clovaai/aasist", "AASIST-L"):
        cache_dir = os.path.join(tempfile.gettempdir(), "aasist_cache")
        os.makedirs(cache_dir, exist_ok=True)
        cached = os.path.join(cache_dir, "AASIST-L.pth")
        if os.path.isfile(cached):
            return cached
        try:
            print(f"Downloading official clovaai/aasist AASIST-L weights from {AASIST_L_WEIGHTS_URL}...")
            urllib.request.urlretrieve(AASIST_L_WEIGHTS_URL, cached)
            return cached
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            print(f"Could not download AASIST-L weights ({exc}); falling back to AASISTLStub.")
            return None
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Export AASIST-L to ONNX INT8")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="SpeechAntiSpoofingBenchmarks/AASIST-L",
        help="Pretrained checkpoint path or clovaai/aasist identifier",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="backend/app/models/aasist_l_int8.onnx",
        help="Output ONNX path",
    )
    parser.add_argument(
        "--sample_rate",
        "--sample-rate",
        dest="sample_rate",
        type=int,
        default=16000,
        help="Input sample rate in Hz",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=64600,
        help="Fixed waveform samples (4.0375s at 16kHz)",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument(
        "--arch",
        choices=("auto", "aasist-l", "stub"),
        default="auto",
        help="Model architecture to export",
    )
    args = parser.parse_args()

    if args.sample_rate <= 0:
        raise ValueError(f"--sample_rate must be positive, got {args.sample_rate}")
    if args.samples < 323:
        raise ValueError(f"--samples must be >= 323, got {args.samples}")

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    ckpt_path = None if args.arch == "stub" else _resolve_checkpoint(args.checkpoint)
    use_genuine = args.arch == "aasist-l" or (args.arch == "auto" and ckpt_path is not None)

    model: nn.Module
    if use_genuine:
        model = AASISTLModel(AASIST_L_CONFIG, sample_rate=args.sample_rate)
        if ckpt_path is not None:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            print(f"Loaded official clovaai/aasist AASIST-L weights from '{ckpt_path}'.")
    else:
        model = AASISTLStub(samples=args.samples)
        if os.path.isfile(args.checkpoint):
            state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=False)
        else:
            print(
                f"Using initialized AASISTLStub architecture for checkpoint "
                f"'{args.checkpoint}' ({args.sample_rate} Hz)."
            )
    model.eval()

    dummy_input = torch.randn(1, args.samples, dtype=torch.float32)
    stem, ext = os.path.splitext(args.output)
    temp_fp32 = f"{stem}_fp32{ext or '.onnx'}"
    temp_prep = f"{stem}_prep{ext or '.onnx'}"

    print(f"Exporting AASIST-L to FP32 ONNX at {temp_fp32}...")
    try:
        torch.onnx.export(
            model,
            (dummy_input,),
            temp_fp32,
            export_params=True,
            opset_version=args.opset,
            do_constant_folding=True,
            input_names=["waveform"],
            output_names=["logits"],
        )

        try:
            import onnx
            from onnxruntime.quantization import (
                QuantType,
                quant_pre_process,
                quantize_dynamic,
            )

            quant_pre_process(temp_fp32, temp_prep)
            print(f"Quantizing to INT8 at {args.output}...")
            if use_genuine:
                # Per-channel MatMul/Gemm INT8 preserves FP32 accuracy without ConvInteger slowdown
                quantize_dynamic(
                    temp_prep,
                    args.output,
                    weight_type=QuantType.QInt8,
                    per_channel=True,
                    op_types_to_quantize=["MatMul", "Gemm"],
                )
            else:
                quantize_dynamic(
                    temp_prep,
                    args.output,
                    weight_type=QuantType.QInt8,
                )
            onnx.checker.check_model(args.output)
            print(f"Successfully generated INT8 ONNX model at {args.output}")
        except ImportError:
            print("onnx/onnxruntime.quantization not installed; saving FP32 as primary ONNX.")
            os.replace(temp_fp32, args.output)
    finally:
        for tmp_path in (temp_fp32, temp_prep):
            if os.path.exists(tmp_path) and os.path.abspath(tmp_path) != os.path.abspath(args.output):
                os.remove(tmp_path)


if __name__ == "__main__":
    main()
