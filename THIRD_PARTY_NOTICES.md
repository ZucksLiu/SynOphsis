# Third-party code

SynOphsis is licensed under CC BY-NC-SA 4.0 (`LICENSE`). It includes code from the projects below, which keep
their own licenses.

| Path | Derived from | License |
|---|---|---|
| `models/synophsis.py`, `samplers.py` | [REPA](https://github.com/sihyun-yu/REPA) and [SiT](https://github.com/willisma/SiT), which build on [DiT](https://github.com/facebookresearch/DiT) | REPA: MIT, reproduced below; see the other projects for theirs |
| `models/synophsis.py` (`PatchEmbed3D`, positional embeddings) | [MAE-ST](https://github.com/facebookresearch/mae_st), [MAE](https://github.com/facebookresearch/mae) | see those projects |
| `models/dinov3/` | [DINOv3](https://github.com/facebookresearch/dinov3), with a 3D (B-scan group) variant | DINOv3 License, full text in `models/dinov3/LICENSE.md` (from the DINOv3 repository, last updated August 19, 2025) |

## REPA license

```
MIT License

Copyright (c) 2024 Sihyun Yu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
