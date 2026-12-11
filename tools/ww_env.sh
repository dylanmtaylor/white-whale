# shellcheck shell=bash
# White Whale environment flags for the bash drivers: `WW_*` names, legacy `DS4_*` as an alias.
# The one place in the shell tooling that knows about the alias (src/env.rs, native/env_flag.cuh and
# tools/ww_env.py are the other three; docs/notes/rename-white-whale-2026-12-09.md, "Stage 1b"). Source it.
#
#   ww_env_import      every exported DS4_X: export it as WW_X when WW_X is unset, then un-export DS4_X
#                      (children see only WW_*; the calling script keeps its own variable). Logs `env: DS4_X is deprecated, use WW_X` once per
#                      variable; when both are set and differ, WW_X wins and a warning is logged.
#   ww_env_kv K=V      print the assignment with a legacy key renamed (and the same one-line report).
#   ww_api_key         print the engine's bearer token (same order as tools/ww_env.py api_key): API_KEY, then
#                      the first non-empty WW_API_KEY / LITELLM_MASTER_KEY / DSV41_API_KEY from the environment,
#                      then from each file of ww_env_files in turn; status 1 when none.
#   ww_env_files       print the env files in lookup order (tools/ww_env.py env_files): $WW_ENV_FILE alone when the
#                      environment sets it; else the file deploy/.env names in its WW_ENV_FILE line, then deploy/.env.
#                      Compose takes them reversed (later --env-file wins), so the bridged file wins there too.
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

_WW_ENV_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ww_env_files() {
    local named
    if [ -n "${WW_ENV_FILE:-}" ]; then printf '%s\n' "$WW_ENV_FILE"; return 0; fi
    if [ -f "$_WW_ENV_REPO/deploy/.env" ]; then
        named=$(grep -E '^WW_ENV_FILE=' "$_WW_ENV_REPO/deploy/.env" | head -1 | cut -d= -f2-)
        # shellcheck disable=SC2088  # a literal ~/ in the file is expanded here, as tools/ww_env.py does
        case $named in "~/"*) named="$HOME/${named#"~/"}" ;; esac
        [ -z "$named" ] || printf '%s\n' "$named"
    fi
    printf '%s\n' "$_WW_ENV_REPO/deploy/.env"
}

ww_api_key() {
    local n f v files=()
    for n in API_KEY WW_API_KEY LITELLM_MASTER_KEY DSV41_API_KEY; do
        [ -n "${!n:-}" ] && { printf '%s\n' "${!n}"; return 0; }
    done
    while IFS= read -r f; do [ -f "$f" ] && files+=("$f"); done < <(ww_env_files)
    # name by name over every file (as Compose resolves ${WW_API_KEY:-${LITELLM_MASTER_KEY}} for the server)
    for n in WW_API_KEY LITELLM_MASTER_KEY DSV41_API_KEY; do
        for f in "${files[@]}"; do
            v=$(grep -E "^$n=" "$f" | head -1 | cut -d= -f2-)
            [ -n "$v" ] && { printf '%s\n' "$v"; return 0; }
        done
    done
    return 1
}
