# Face Mask Detection using CNN

Train a convolutional neural network from scratch to classify a single face image as **With Mask** or **Without Mask**. Run the numbered steps in order. The project folder is `D:\Projects\Face Mask Detection`.

## 1. Set up Python

Choose **Windows CPU** or **Ubuntu WSL2 GPU**. You can train in WSL2 and serve the saved `.keras` model from either environment. If you want to use both environments, finish their setup separately.

### Option A · Windows CPU

Run these commands in PowerShell. They use your installed 64-bit Python 3.13 and keep dependencies inside a virtual environment. Calling its Python executable directly works without changing PowerShell's execution policy.

```powershell
Set-Location -LiteralPath 'D:\Projects\Face Mask Detection'
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import tensorflow as tf; print(tf.__version__); print(tf.reduce_sum(tf.ones((2, 2))).numpy())"
```

The last command should print TensorFlow's version and `4.0`. If TensorFlow reports a missing Visual C++ DLL, install the x64 Visual C++ Redistributable as described in the [TensorFlow Windows installation guide](https://www.tensorflow.org/install/pip#windows-native).

### Option B · Ubuntu WSL2 GPU

Your RTX 3050 Laptop GPU has 4 GB of VRAM. A one-batch training check with synthetic images verified that TensorFlow 2.22.0 can train on it in Ubuntu WSL2. Ubuntu has Python 3.14. TensorFlow runs its CUDA training inside WSL2. The extra `[and-cuda]` installs the TensorFlow build's NVIDIA dependencies into your virtual environment. The GPU setup downloads several large packages and uses disk-backed temporary storage. [TensorFlow WSL2 installation guide](https://www.tensorflow.org/install/pip#windows-wsl2).

From PowerShell, open Ubuntu with `wsl -d Ubuntu`. Run the following commands **in Ubuntu**. The first two commands install Python's virtual environment support. The Linux environment lives in your Ubuntu home directory, while the notebook and shared model stay on `D:`.

```bash
sudo apt update
sudo apt install python3-venv
python3 -m venv ~/face-mask-venv
source ~/face-mask-venv/bin/activate
cd '/mnt/d/Projects/Face Mask Detection'
python -m pip install --upgrade pip
TMPDIR=/var/tmp python -m pip install -r requirements.txt 'tensorflow[and-cuda]==2.22.0'
nvidia-smi
python -c 'import tensorflow as tf; gpus = tf.config.list_physical_devices("GPU"); print(gpus); assert gpus, "TensorFlow cannot see a GPU"'
```

The last command should list a GPU. If it reports an empty list despite `nvidia-smi` finding the GPU, follow the library setup in the linked TensorFlow guide or use the Windows CPU option. If training runs out of GPU memory, restart the notebook kernel, change `BATCH_SIZE` to `16` in notebook step 1, and rerun the cells from the top.

## 2. Check the included Kaggle dataset

The [Face Mask Detection Dataset by Omkar Gurav](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) is already downloaded and extracted. The notebook opens these folders directly.

| Folder | Label | Image files |
| --- | --- | ---: |
| `dataset/data/without_mask/` | 0 · Without Mask | 3,828 |
| `dataset/data/with_mask/` | 1 · With Mask | 3,725 |

The archive contains **7,553 images**. Of these, 39 have PNG contents despite their .jpg filenames. TensorFlow reads the image contents to identify the format. Notebook step 2 checks which images decode successfully and removes byte-identical duplicates before splitting, so its usable counts may be lower.

If you need to restore the dataset later, download the ZIP from the linked Kaggle page and extract it into `dataset/`. Keep the two class folders together under `dataset/data/` or directly under `dataset/`.

## 3. Train, evaluate, and save the CNN

Start JupyterLab from your chosen environment.

**PowerShell · Windows CPU**

```powershell
Set-Location -LiteralPath 'D:\Projects\Face Mask Detection'
.\.venv\Scripts\python.exe -m jupyterlab
```

**Ubuntu · WSL2 GPU**

```bash
source ~/face-mask-venv/bin/activate
cd '/mnt/d/Projects/Face Mask Detection'
python -m jupyterlab
```

Open the local address printed in your terminal if a browser tab does not open automatically. In JupyterLab, open **Face_Mask_Detection.ipynb** and select the **Python 3 (ipykernel)** kernel. Run each cell with **Shift+Enter**. Wait for the training cell to finish before moving on.

| Notebook step | What to look for |
| --- | --- |
| 1–2 | TensorFlow version, detected training device, dataset path and class counts |
| 3 | Separate training, validation and held-out test sets with both classes represented |
| 4 | Two example images resized to 96 × 96 RGB pixels |
| 5 | Summary of the CNN, including its normalization layer and trainable weights |
| 6–7 | Epoch results and accuracy/loss graphs saved to `outputs/training_curves.png` |
| 8 | Held-out test accuracy and loss printed in the notebook |
| 9 | `models/face_mask_cnn.keras` saved and reloaded, with one example prediction |
| 10 | Instructions for checking the Streamlit prediction and interpreting its confidence |

Save the notebook after it finishes to keep the plots and metrics. If you change settings or rebuild the model, restart the kernel and rerun from step 1 so the results all come from the same experiment.

## 4. Launch the Streamlit app

After step 9 saves the model, open a **second terminal** and use one of these sets of commands.

**PowerShell · Windows**

```powershell
Set-Location -LiteralPath 'D:\Projects\Face Mask Detection'
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address localhost
```

**Ubuntu · WSL2**

```bash
source ~/face-mask-venv/bin/activate
cd '/mnt/d/Projects/Face Mask Detection'
python -m streamlit run app.py --server.address localhost
```

Open the local address printed by Streamlit. Upload a JPG or PNG showing one face. The app displays a preview, **With Mask** or **Without Mask**, and a confidence percentage. Use a photo from outside the training dataset for each class when trying it out. Close the app with **Ctrl+C** in its terminal.

The input is the whole uploaded image. Use a close crop of a single face for the clearest result. Confidence comes from the model's sigmoid score and can differ from its accuracy on new photos.

## Submission files

- `Face_Mask_Detection.ipynb` with the saved outputs and explanations.
- `models/face_mask_cnn.keras` generated by notebook step 9.
- `app.py`, `mask_images.py`, and `requirements.txt` to reproduce the app.
- `outputs/training_curves.png` generated by notebook step 7.

