# shellcheck shell=bash
# White Whale environment flags for the bash drivers: `WW_*` names, legacy `DS4_*` as an alias.
# The one place in the shell tooling that knows about the alias (src/env.rs, native/env_flag.cuh and
# tools/ww_env.py are the other three; docs/rename-white-whale-2026-12-09.md, "Stage 1b"). Source it.
#
#   ww_env_import      every exported DS4_X: export it as WW_X when WW_X is unset, then un-export DS4_X
#                      (children see only WW_*; the calling script keeps its own variable). Logs `env: DS4_X is deprecated, use WW_X` once per
#                      variable; when both are set and differ, WW_X wins and a warning is logged.
#   ww_env_kv K=V      print the assignment with a legacy key renamed (and the same one-line report).
_WW_ENV_REPORTED=${_WW_ENV_REPORTED:-}

_ww_env_report() { # _ww_env_report LEGACY WW differ(0|1)
    case " $_WW_ENV_REPORTED " in *" $2 "*) return 0 ;; esac
    _WW_ENV_REPORTED="$_WW_ENV_REPORTED $2"
    if [ "$3" = 1 ]; then
        echo "env: warning: $2 and $1 are both set and differ; using $2 ($1 is deprecated)" >&2
    else
        echo "env: $1 is deprecated, use $2" >&2
    fi
}

ww_env_import() {
    local name ww
    for name in $(compgen -e); do
        case $name in DS4_?*) ;; *) continue ;; esac
        ww="WW_${name#DS4_}"
        if [ -z "${!ww+x}" ]; then
            export "$ww=${!name}"
            _ww_env_report "$name" "$ww" 0
        elif [ "${!ww}" != "${!name}" ]; then
            _ww_env_report "$name" "$ww" 1
        else
            _ww_env_report "$name" "$ww" 0
        fi
        export "$ww"  # a set-but-unexported WW_X must still reach the children
        export -n "$name"
    done
}

ww_env_kv() {
    local kv=$1 key=${1%%=*}
    case $key in
    DS4_?*)
        local ww="WW_${key#DS4_}"
        _ww_env_report "$key" "$ww" 0
        printf '%s\n' "$ww=${kv#*=}"
        ;;
    *) printf '%s\n' "$kv" ;;
    esac
}
