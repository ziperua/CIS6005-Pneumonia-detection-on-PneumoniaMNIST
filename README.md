# CIS6005 – Pneumonia detection on PneumoniaMNIST

Comparison of an MLP, a CNN and VGG16 transfer learning for classifying chest X-rays as normal or pneumonia.

## Files

| File | Content |
|---|---|
| `eda_01.ipynb` | Data loading and exploratory data analysis |
| `mlp_cnn_vgg16_models.ipynb` | Preprocessing, training, CNN experiments and test evaluation of all models |
| `mlp.keras`, `cnn.keras` | Trained MLP and final CNN |
| `vgg16_ft.weights.h5` | Weights of the fine-tuned VGG16 |
| `requirements.txt` | Python packages and versions |

## How to run

```bash
conda create -n ds python=3.12
conda activate ds
python -m pip install -r requirements.txt
jupyter notebook
```

Run `eda_01.ipynb`, then `mlp_cnn_vgg16_models.ipynb` (Kernel → Restart & Run All).
The dataset is downloaded automatically by the `medmnist` package on the first run.
All models train on a CPU in a few minutes; a random seed (42) is fixed.

## Loading the trained models

```python
import keras
mlp = keras.models.load_model('mlp.keras')
cnn = keras.models.load_model('cnn.keras')
```

For VGG16 only the weights are saved (the full model with optimizer state is over 100 MB).
Build the model with the code in `mlp_cnn_vgg16_models.ipynb`, unfreeze block 5 as in the notebook, then:

```python
model_fe.load_weights('vgg16_ft.weights.h5')
```
