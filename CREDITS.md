# Credits

This project stands on other people's work. None of the code below is copied into this
repository: the libraries are installed as dependencies, and the methods were written anew
from their papers.

## Talking to the meter

- **[sense_energy](https://github.com/scottbonline/sense)** by Scott Belisle and contributors (MIT) is the
  unofficial client for the Sense API that the Sense adapter uses to log in and stream live power.
  This project started from it.

## Methods

- **Non-intrusive load monitoring**, the idea of finding appliances in one whole-home reading:
  G. W. Hart, "Nonintrusive appliance load monitoring", *Proceedings of the IEEE* 80(12), 1870–1891, 1992.
  [doi:10.1109/5.192069](https://doi.org/10.1109/5.192069). Pairing switch-ons with switch-offs of the same size goes back to it.
- **Seq2Point**, our baseline (`nilm/seq2point.py`): C. Zhang, M. Zhong, Z. Wang, N. Goddard, C. Sutton,
  "Sequence-to-point learning with neural networks for non-intrusive load monitoring", AAAI 2018.
  [arXiv:1612.09106](https://arxiv.org/abs/1612.09106)
- **Neural NILM**, deep networks for this task: J. Kelly, W. Knottenbelt, "Neural NILM: Deep neural networks
  applied to energy disaggregation", BuildSys 2015. [arXiv:1507.06594](https://arxiv.org/abs/1507.06594)
- **U-Net**, the shape of our main network: O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional networks
  for biomedical image segmentation", 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597)
- **Transformer**, its middle layers: A. Vaswani et al., "Attention is all you need", 2017.
  [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- **HDBSCAN**, which groups similar runs of unknown loads: R. Campello, D. Moulavi, J. Sander, "Density-based
  clustering based on hierarchical density estimates", PAKDD 2013.
  [doi:10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14)

To compare methods on public data sets, see [NILMTK](https://github.com/nilmtk/nilmtk) (N. Batra et al., 2014,
[arXiv:1404.3878](https://arxiv.org/abs/1404.3878)). It is not used here.

## Libraries

PyTorch, NumPy, SciPy, pandas and scikit-learn (BSD-style), Apache Arrow and aiohttp (Apache 2.0), FastAPI (MIT),
Uvicorn (BSD), Eclipse Paho MQTT (EPL 2.0 or BSD), aMQTT (MIT, tests only), Matplotlib (its own BSD-style license) and
JupyterLab (BSD). Each keeps its own license.

## Interface

The app's page is written from scratch. Its ideas owe much to the Sense app (bubbles sized by power, a feed of what ran)
and the Emporia app (cost next to energy). No artwork or code of theirs is used.

## Names

Sense, Emporia, Home Assistant and other names belong to their owners and only say what this project works with.
It is not made, supported or endorsed by any of them.

The code and documents were written with the help of Claude (Anthropic).
