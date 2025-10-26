from setuptools import Command, find_packages, setup

__lib_name__ = "MVGRLST"
__lib_version__ = "1.1.1"
__description__ = "stDSGCL:Dual Spatially-Aware Graph Contrastive Learning for Identifying Spatial Domains in Spatial Transcriptomics"
__url__ = "https://github.com/yumengg123/stDSGCL"
__author__ = "Xiaohua Yu"
__author_email__ = "y15194062763@163.com"
__license__ = "  "
__keywords__ = ["spatial transcriptomics","multi-view","graph convolutional networks","graph attention net-work ","graph contrastive learning"]
__requires__ = ["requests",]

with open("README.rst", "r", encoding="utf-8") as f:
    __long_description__ = f.read()

setup(
    name = __lib_name__,
    version = __lib_version__,
    description = __description__,
    url = __url__,
    author = __author__,
    author_email = __author_email__,
    license = __license__,
    packages = ["MVGRLST"],
    install_requires = __requires__,
    zip_safe = False,
    include_package_data = True,
    long_description = """  """,
    long_description_content_type="text/markdown"
)
