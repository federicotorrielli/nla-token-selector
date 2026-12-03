#!/usr/bin/env bash
# notify.sh <message>: push a short message to the ntfy topic of the project (.ntfy_topic).
# Messages carry only job names and states, never data or credentials.
curl -s -m 20 -H "Title: nla server" -d "$*" https://ntfy.sh/$(cat /work/dfm/nla-v2/.ntfy_topic) > /dev/null
