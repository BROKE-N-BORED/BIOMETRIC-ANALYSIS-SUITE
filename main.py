#!/usr/bin/env python3
"""Biometric Analysis Suite — entry point."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from biometric_suite.app import main

if __name__ == "__main__":
    main()
