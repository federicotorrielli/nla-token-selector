#!/usr/bin/env bash
# notify.sh <message>: push a short message to the ntfy topic of the project (.ntfy_topic).
# Messages carry only job names and states, never data or credentials.
curl -s -m 20 -H "Title: nla server" -d "$*" https://ntfy.sh/$(cat "$(dirname "$0")/../.ntfy_topic") > /dev/null
