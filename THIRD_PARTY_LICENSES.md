# Third-party notices

## CODINE

Upstream: https://github.com/nuletizia/CODINE-copula-estimator

The following notice accompanies the CODINE-derived components. The separator, experiment protocols and local extensions remain separately attributed to the article authors.

MIT License

Copyright (c) 2025 Nicola Novello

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

## External dependencies

NumPy, SciPy, PyTorch, scikit-learn, pandas, Matplotlib and Numba are installed as dependencies; their code is not vendored. Their respective licences continue to apply.

## Comparator implementations

CCCA and ECOPICA are the project's documented equation-based reconstructions. The older GPL CoS translation and author-code CCCA ports are not included. CorInfoMax is omitted because the archived upstream has no redistribution licence. JADE is omitted because our Python translation derives from J.-F. Cardoso's MATLAB code, which has no licence permitting redistribution. See the comparator notices.

## RADICAL

The included routine is Soukaina Elharouri's Python translation of MATLAB RADICAL 1.2 by Erik G. Learned-Miller and John W. Fisher III. The authors identify their original source code as public domain in [ICA Using Spacings Estimates of Entropy](https://jmlr.org/papers/v4/learned-miller03a.html), *Journal of Machine Learning Research* **4** (2003), 1271–1295.

The [RADICAL project page](https://people.cs.umass.edu/~elm/ICA/) provides the MATLAB release. The Python translation is covered by this repository's [MIT license](LICENSE); see the [local notice](comparators/radical/README.md).
