from setuptools import find_packages, setup

setup(
    name="lesionx-vision-ai",
    version="0.1.0",
    description="Patient-centric dermoscopic phenotype modeling framework",
    packages=find_packages(where="."),
    python_requires=">=3.10",
    install_requires=[
        "torch", "torchvision", "numpy", "pandas", "opencv-python", "Pillow",
        "scikit-learn", "scipy", "albumentations", "matplotlib", "seaborn",
        "plotly", "streamlit", "reportlab", "tensorboard", "PyYAML", "tqdm",
        "pytest", "lightgbm",
    ],
)
