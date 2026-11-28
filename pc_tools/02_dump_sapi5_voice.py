#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Пакетная выгрузка любого системного голоса Windows SAPI5 в WAV (с докачкой при сбоях питания)."""
import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location('_sapi_impl', Path(__file__).with_name('02_dump_sapi5_nikolai.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

if __name__ == '__main__':
    _mod.main()
