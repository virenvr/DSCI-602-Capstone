#!/bin/bash
# foamexec.sh - run one command with OpenFOAM's environment loaded (used as --foam-prefix, natively or
# inside the Apptainer image). Set FOAM_BASHRC to point at a specific etc/bashrc.
set +u
for rc in "$FOAM_BASHRC" /usr/lib/openfoam/openfoam*/etc/bashrc /opt/openfoam*/etc/bashrc \
          /opt/OpenFOAM/OpenFOAM-*/etc/bashrc /usr/share/openfoam/etc/bashrc; do
    if [ -n "$rc" ] && [ -f "$rc" ]; then source "$rc" >/dev/null 2>&1; break; fi
done
exec "$@"
