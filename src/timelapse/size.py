"""Output dimensions shared by the GPU and software scalers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Size:
    width: int
    height: int

    def __str__(self) -> str:
        return f"{self.width}x{self.height}"


def scaled_size(request: Size, source: Size) -> Size:
    """The output size for a requested WxH, where -1 on one side keeps the source's aspect ratio."""
    if request.width == -1:
        return Size(_even(request.height * source.width / source.height), request.height)
    if request.height == -1:
        return Size(request.width, _even(request.width * source.height / source.width))
    return request


def _even(x: float) -> int:
    # 4:2:0 video needs even dimensions.
    return max(2, 2 * round(x / 2))
