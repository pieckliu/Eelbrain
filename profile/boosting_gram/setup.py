"""Build the Gram-matrix boosting prototype in place: ``python setup.py build_ext --inplace``

Uses the same OpenMP flags as Eelbrain's boosting extension.
"""
import sys

import numpy as np
from Cython.Build import cythonize
from setuptools import Extension, setup

if sys.platform == 'win32':
    compile_args = ['/openmp']
    link_args = []
elif sys.platform == 'darwin':
    compile_args = ['-Xpreprocessor', '-fopenmp']
    link_args = ['-lomp']
else:
    compile_args = ['-fopenmp']
    link_args = ['-fopenmp']

extension = Extension('gram_opt', ['gram_opt.pyx'], include_dirs=[np.get_include()], extra_compile_args=compile_args, extra_link_args=link_args)
setup(ext_modules=cythonize([extension]))
