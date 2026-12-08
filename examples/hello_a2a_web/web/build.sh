#!/bin/bash
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
UI="${1:?path to magenta-realtime/examples/hello_a2a/ui}"
(cd "$UI" && npx vite build >/dev/null && node ../../common/react_ui/postbuild.js >/dev/null)
python3 - "$UI/dist/index.html" "$HERE/host.js" "$HERE/../static/index.html" <<'PY'
import sys
html = open(sys.argv[1]).read()
host = open(sys.argv[2]).read()
html = html.replace("<head>", "<head>\n<script>\n" + host.replace("</script", "<\\/script") + "\n</script>", 1)
html = html.replace("<title>", "<title>Magenta RT 3 · ", 1) if "<title>" in html else html
open(sys.argv[3], "w").write(html)
PY
echo "built $HERE/../static/index.html"
