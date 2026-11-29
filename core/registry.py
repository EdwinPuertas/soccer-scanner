"""Registro de plugins: chequeos, banderas y conectores (copiado de nba-scanner).

Para agregar un elemento nuevo:
    1. Crea un archivo en rules/checks/, rules/flags/ o connectors/.
    2. Decóralo con @CHECKS.register("nombre"), @FLAGS.register(...) o @CONNECTORS.register(...).
    3. Actívalo (y dale peso, si es un chequeo) en rules/config.json.

Solo librería estándar.
"""
from __future__ import annotations

import importlib
import pkgutil
from typing import Callable


class Registry:
    def __init__(self, kind: str):
        self.kind = kind
        self._items: dict[str, Callable] = {}
        self._meta: dict[str, dict] = {}

    def register(self, name: str, **meta):
        def deco(obj):
            if name in self._items:
                raise ValueError(f"{self.kind} '{name}' ya está registrado")
            self._items[name] = obj
            self._meta[name] = {"name": name, **meta}
            return obj
        return deco

    def get(self, name: str):
        try:
            return self._items[name]
        except KeyError:
            raise KeyError(f"{self.kind} '{name}' no existe. Disponibles: {sorted(self._items)}") from None

    def names(self) -> list[str]:
        return sorted(self._items)

    def meta(self, name: str) -> dict:
        return dict(self._meta[name])

    def __contains__(self, name: str) -> bool:
        return name in self._items


CHECKS = Registry("check")
FLAGS = Registry("flag")
CONNECTORS = Registry("connector")


def autodiscover(package: str) -> list[str]:
    """Importa todos los módulos de un paquete para que se registren solos."""
    pkg = importlib.import_module(package)
    loaded = []
    for mod in pkgutil.iter_modules(pkg.__path__):
        if not mod.name.startswith("_"):
            importlib.import_module(f"{package}.{mod.name}")
            loaded.append(mod.name)
    return loaded
