"""
Platypus で同梱している radiance_denoise をトップレベル import できるようにする。

このリポジトリ内の radiance_denoise は
`radiance_denoise/radiance_denoise/` に実体があるため、
作業ディレクトリ（= リポジトリルート）が sys.path にあると
`import radiance_denoise` が空の namespace package として解決され、
API（denoise, denoise_native 等）が見えなくなる。

libraw_enhanced と同じ方式で、内側パッケージの API を re-export する。
ネイティブ拡張は `radiance_denoise/native/`（C++ ソース）とディレクトリ名が
衝突するため `radiance_denoise.native` 経由では辿れない。よって
`from radiance_denoise import denoise_native` の形で使うこと。
"""

from .radiance_denoise import *  # re-export packaged API (denoise, estimate_noise, ...)
from .radiance_denoise.native import (  # native backend (CPU/OpenMP + Metal)
    HAVE_NATIVE,
    denoise_native,
    metal_available,
)
