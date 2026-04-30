from setuptools import setup, find_packages


setup(
    name="UNet",
    version="0.0.1",
    packages=find_packages(where="src"),
    package_dir={"" : "src"},
)

# root folder : pip install -e .