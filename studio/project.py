"""The v1 project model under its v1 name, for the v1 export modules in studio/export (run on a flattened v2 project)."""
from .legacy.project_v1 import *  # noqa: F401,F403
from .legacy.project_v1 import Project, Store, read_mesh, write_mesh, smooth_normals, slug, DEFAULT_SURFACES  # noqa: F401
