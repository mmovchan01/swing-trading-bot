#!/usr/bin/env bash
# Изолированные рабочие копии проекта (git worktree) для параллельных агентов.
#
#   ./scripts/worktree.sh new <slug>     # .worktrees/<slug> на ветке agent/<slug>
#   ./scripts/worktree.sh list           # список копий
#   ./scripts/worktree.sh remove <slug>  # удалить копию и ветку
#
# Каждый агент работает в своей копии и не задевает основную версию проекта.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || {
  echo "Ошибка: это не git-репозиторий." >&2
  exit 1
}
DIR="$ROOT/.worktrees"

usage() {
  sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
}

check_slug() {
  local slug="$1"
  [[ "$slug" =~ ^[a-z0-9][a-z0-9._-]*$ ]] || {
    echo "Ошибка: слаг только строчными латинскими буквами, цифрами, точкой, '_' и '-'." >&2
    exit 1
  }
  [[ "$slug" != "main" && "$slug" != "master" ]] || {
    echo "Ошибка: '$slug' — имя основной ветки." >&2
    exit 1
  }
}

cmd_new() {
  local slug="${1:-}"
  [[ -n "$slug" ]] || { echo "Ошибка: нужен слаг." >&2; usage; exit 1; }
  check_slug "$slug"

  local path="$DIR/$slug" branch="agent/$slug"
  [[ -e "$path" ]] && { echo "Ошибка: $path уже существует." >&2; exit 1; }
  git show-ref --verify --quiet "refs/heads/$branch" && {
    echo "Ошибка: ветка $branch уже существует." >&2
    echo "Посмотреть: git log --oneline $branch" >&2
    exit 1
  }

  mkdir -p "$DIR"
  git worktree add -b "$branch" "$path"
  echo
  echo "Готова изолированная копия:"
  echo "  папка:  $path"
  echo "  ветка:  $branch"
  echo
  echo "Дальше: cd \"$path\" — это отдельная рабочая директория агента."
  echo "Слияние: git merge $branch (из основной ветки)."
}

cmd_list() {
  echo "Копии в .worktrees/:"
  if [[ -d "$DIR" ]] && [[ -n "$(ls -A "$DIR" 2>/dev/null)" ]]; then
    for d in "$DIR"/*/; do
      local name branch
      name="$(basename "$d")"
      branch="$(git -C "$d" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
      printf '  %-20s %s\n' "$name" "$branch"
    done
  else
    echo "  (пусто)"
  fi
  echo
  echo "Все worktree репозитория:"
  git worktree list
}

cmd_remove() {
  local slug="${1:-}"
  [[ -n "$slug" ]] || { echo "Ошибка: нужен слаг." >&2; usage; exit 1; }
  check_slug "$slug"

  local path="$DIR/$slug" branch="agent/$slug"
  [[ -d "$path" ]] || { echo "Ошибка: нет копии $path" >&2; exit 1; }

  if [[ -n "$(git -C "$path" status --porcelain)" ]]; then
    echo "Ошибка: в $path есть незакоммиченные изменения — сначала закоммить." >&2
    exit 1
  fi

  git worktree remove "$path"
  if git show-ref --verify --quiet "refs/heads/$branch"; then
    git branch -D "$branch"
  fi
  echo "Удалены копия $path и ветка $branch."
}

case "${1:-}" in
  new)    shift; cmd_new "$@" ;;
  list|ls) cmd_list ;;
  remove|rm) shift; cmd_remove "$@" ;;
  *) usage; exit 1 ;;
esac
