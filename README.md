# How Does Adding Noise Regularize a Neural Network?

A blog post with interactive figures. Small networks are trained in PyTorch with noise on the inputs, the weights or the labels. The web page shows the saved results.

**Read the post: <https://namjoong0130.github.io/Noise-applying-for-regularization/>**

## Files

| Path | What it is |
|---|---|
| `train.py` | All training and evaluation. Writes `data/` and `results.json` |
| `notebooks/train_colab.ipynb` | The same code, ready to run on Google Colab |
| `notebooks/build_notebook.py` | Rebuilds the notebook after `train.py` changes |
| `tests/check.py` | Gradient, zero-noise and theory checks |
| `index.html`, `css/`, `js/` | The blog post. JavaScript only draws; it trains nothing |
| `data/` | Generated results used by the page |
| `results.json` | Main numbers over 10 seeds |

## Train

On Colab: upload `notebooks/train_colab.ipynb`, choose *Runtime > Run all*, and unzip the downloaded `results.zip` in this folder.

On your own computer:

```
pip install torch numpy matplotlib pillow
python train.py
python tests/check.py
```

After editing `train.py`, run `python notebooks/build_notebook.py`.

Results can differ slightly between computers, because rounding differences grow over thousands of training steps. Use numbers from the `results.json` that belongs to the published `data/`.

## View

Visit <https://namjoong0130.github.io/Noise-applying-for-regularization/>, or open `index.html` in a browser.
