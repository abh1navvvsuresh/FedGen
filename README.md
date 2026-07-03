# FedGen: Federated Diffusion MRI Generation

FedGen is a Federated Learning-based Diffusion Model framework for privacy-preserving synthetic MRI image generation.

The project combines Flower Federated Learning and PyTorch Diffusion Models to generate realistic MRI-like images without sharing sensitive patient data between hospitals.

## Features

- Federated Learning using Flower
- Diffusion-based MRI Image Generation
- Privacy-Preserving Training
- Multi-Client Hospital Simulation
- Synthetic MRI Sampling
- PyTorch-based Implementation

## Project Architecture

```
Hospitals (Clients)
       |
       v
Flower Federated Server
       |
       v
Global Diffusion Model
       |
       v
Synthetic MRI Generation
```

## Project Structure

```text
FedGen/
│
├── clients/
│   ├── hospital1.py
│   ├── hospital2.py
│   ├── hospital3.py
│   ├── hospital1_client.py
│   ├── hospital2_client.py
│   └── hospital3_client.py
│
├── diffusion/
│   ├── diffusion.py
│   ├── pretrained_diffusion.py
│   ├── train_local.py
│   ├── train_federated.py
│   ├── sample.py
│   ├── unet.py
│   └── mri_dataset.py
│
├── server/
│   └── server.py
│
├── results/
│
├── requirements.txt
├── generate.py
├── enhance.py
├── evaluate_metrics.py
└── demo.py
```

## Technologies Used

- Python
- PyTorch
- Flower
- NumPy
- Matplotlib
- OpenCV

## Installation

```bash
git clone https://github.com/abh1navvvsuresh/FedGen.git
cd FedGen

pip install -r requirements.txt
```

## Run Federated Training

```bash
python server/server.py
```

In separate terminals:

```bash
python clients/hospital1_client.py
python clients/hospital2_client.py
python clients/hospital3_client.py
```

## Generate Synthetic MRI Images

```bash
python generate.py
```

## Sample Results

Generated MRI samples are available in:

```text
results/synthetic/
```

## Future Improvements

- Differential Privacy Integration
- Secure Aggregation
- Real MRI Dataset Support
- Advanced Diffusion Architectures
- Cloud-based Federated Deployment

## Author

**Abhinav Suresh**

B.Tech Computer Science and Engineering (AI & ML)

Dubai, UAE

GitHub: https://github.com/abh1navvvsuresh
