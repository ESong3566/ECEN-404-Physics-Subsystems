#!/usr/bin/env bash
# Load into your current WSL terminal: source ./commands.sh
# This does not edit shell startup files or saved study settings.
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    printf '%s\n' 'Use: source ./commands.sh (shortcuts belong in your current terminal).'
    exit 2
fi
PINN_COMMAND_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)" || return 2

pinn() {
    local pinn_python="${PINN_COMMAND_ROOT}/venv/bin/python"
    if [[ ! -x "$pinn_python" ]]; then
        printf 'Missing project Python: %s\n' "$pinn_python" >&2
        return 2
    fi
    "$pinn_python" -B "${PINN_COMMAND_ROOT}/commands.py" "$@"
}
train()    { pinn train "$@"; }
compare()  { pinn compare "$@"; }
view()     { pinn view "$@"; }
webgui() { pinn webgui "$@"; }
learnability() { pinn learnability "$@"; }
synthesize() { pinn synthesize "$@"; }
dpm() { pinn dpm "$@"; }
pinnhelp() { pinn --help; }

# Only Bash can persist settings in the terminal that launched Python.
# Values affect future train commands in this terminal, not saved studies.
neurons() {
    if [[ $# -eq 0 ]]; then
        printf 'Neurons per hidden layer: %s; hidden layers: %s\n' \
            "${PINN_HIDDEN:-training_setup.py default}" "${PINN_DEPTH:-training_setup.py default}"
        return 0
    fi
    if [[ $# -eq 1 && "$1" == reset ]]; then
        unset PINN_HIDDEN PINN_DEPTH
        printf '%s\n' 'Future train commands use training_setup.py architecture defaults.'
        return 0
    fi
    if [[ $# -gt 2 || ! "$1" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' 'Use: neurons WIDTH [DEPTH], neurons, or neurons reset. Values must be positive integers.' >&2
        return 2
    fi
    if [[ $# -eq 2 && ! "$2" =~ ^[1-9][0-9]*$ ]]; then
        printf '%s\n' 'DEPTH must be a positive integer.' >&2
        return 2
    fi
    export PINN_HIDDEN="$1"
    if [[ $# -eq 2 ]]; then
        export PINN_DEPTH="$2"
    fi
    neurons
    printf '%s\n' 'Use a new study name after changing architecture.'
}
printf '%s\n' 'PINN native-circuit commands ready: train, compare, view, webgui, learnability, neurons, synthesize. Use pinnhelp for examples.'
