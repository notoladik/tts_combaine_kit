#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Универсальная ревизия, обрезка тишины, нормализация 22050 Гц и расстановка ударений для любого голоса."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location('_prep_impl', Path(__file__).with_name('01_prepare_denis.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

if __name__ == '__main__':
    _mod.main()
