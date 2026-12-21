#!/usr/bin/env bash
# Key-free smoke test of the Docker image (PROGRESS.md D70). CI runs it on every push.
#
#   1. The image's default command starts with no data and no key. /health answers and says
#      why the pipeline is not ready; /ready and /query answer 503 with that reason, no hang.
#   2. `docrag sample` writes, parses and indexes the offline sample into a data volume: three
#      synthetic filings, stub models, no key, no download.
#   3. The default command serves the sample (DOCRAG_STUB=1, DOCRAG_CONFIG=configs/sample.yaml).
#      /health and /ready report ready, Docker's HEALTHCHECK (on /ready) turns healthy, a page
#      image renders, the search preview (/retrieve) returns pages and a page thumbnail renders
#      (D76), and one JSON and one streamed /query return an answer whose citation is grounded
#      and drawn.
#
# Usage: scripts/docker_smoke.sh [image]     (default: docrag:ci)
set -euo pipefail

IMAGE="${1:-docrag:ci}"
NAME=docrag-smoke
VOLUME=docrag-smoke-data
PORT=8000
URL="http://127.0.0.1:${PORT}"
QUESTION="How many manufacturing plants does Bolt operate?"
WORK="$(mktemp -d)"

cleanup() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    echo "--- last 80 lines of the container log"
    docker logs --tail 80 "$NAME" 2>&1 || true
    docker rm -f "$NAME" >/dev/null || true
  fi
  docker volume rm -f "$VOLUME" >/dev/null 2>&1 || true
}
trap cleanup EXIT

step() { echo; echo "=== $*"; }

# wait_for <seconds> <python expression on the /health JSON, bound to d>
wait_for() {
  local deadline=$((SECONDS + $1)) body=""
  while ((SECONDS < deadline)); do
    if body=$(curl -fsS --max-time 5 "$URL/health" 2>/dev/null) &&
      python3 -c "import json, sys; d = json.load(sys.stdin); sys.exit(0 if ($2) else 1)" <<<"$body"; then
        echo "health: $body"
        return 0
    fi
    sleep 2
  done
  echo "timed out after $1 s; last /health: ${body:-no answer}"
  return 1
}

# post <file> <json body> [extra curl args...] -> prints the HTTP status
post() {
  local out="$1" body="$2"
  shift 2
  curl -sS --max-time 60 -o "$out" -w '%{http_code}' -X POST "$URL/query" \
    -H 'content-type: application/json' -d "$body" "$@"
}

step "1. no data, no key: the default command starts and says why it is not ready"
docker run -d --name "$NAME" -p "$PORT:8000" "$IMAGE" >/dev/null
wait_for 120 'd["status"] == "error" and d["error"] and d["ready"] is False'
code=$(post "$WORK/q1.json" "{\"question\": \"$QUESTION\"}")
echo "POST /query -> $code: $(cat "$WORK/q1.json")"
test "$code" = 503
python3 -c "import json, sys; assert 'docrag index' in json.load(open(sys.argv[1]))['detail']" "$WORK/q1.json"
code=$(curl -sS --max-time 10 -o "$WORK/ready1.json" -w '%{http_code}' "$URL/ready")
echo "GET /ready -> $code: $(cat "$WORK/ready1.json")"
test "$code" = 503
docker rm -f "$NAME" >/dev/null

step "2. docrag sample: the offline sample into a data volume (stub models, no key)"
docker run --rm -v "$VOLUME:/app/data" "$IMAGE" docrag sample

step "3. the default command serves the sample"
docker run -d --name "$NAME" -p "$PORT:8000" -v "$VOLUME:/app/data" \
  -e DOCRAG_STUB=1 -e DOCRAG_CONFIG=configs/sample.yaml "$IMAGE" >/dev/null
wait_for 180 'd["status"] == "ok" and d["ready"] is True and d["stub"] is True'

code=$(curl -sS --max-time 10 -o "$WORK/ready3.json" -w '%{http_code}' "$URL/ready")
echo "GET /ready -> $code: $(cat "$WORK/ready3.json")"
test "$code" = 200
curl -fsS --max-time 10 "$URL/config" -o "$WORK/config.json"
python3 - "$WORK/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
assert c["served"] == "sample", c["served"]
print("config: served", c["served"], "run", c["run_hash"])
PY

code=$(curl -sS --max-time 30 -o "$WORK/page.png" -w '%{http_code}' "$URL/docs/BOLT_2024/page/1.png")
echo "GET /docs/BOLT_2024/page/1.png -> $code, $(wc -c <"$WORK/page.png") bytes"
test "$code" = 200
python3 -c "import sys; assert open(sys.argv[1], 'rb').read(8) == b'\x89PNG\r\n\x1a\n'" "$WORK/page.png"

code=$(curl -sS --max-time 30 -o "$WORK/retrieve.json" -w '%{http_code}' --get \
  --data-urlencode "q=$QUESTION" "$URL/retrieve")
echo "GET /retrieve -> $code"
test "$code" = 200
python3 - "$WORK/retrieve.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["search_only"] is True and d["pages"], d
assert all(p["page"] >= 1 for p in d["pages"]), d
print("preview:", [(p["doc_id"], p["page"]) for p in d["pages"]], d["latency_ms"], "ms")
PY

code=$(curl -sS --max-time 30 -o "$WORK/thumb.webp" -w '%{http_code}' "$URL/docs/BOLT_2024/thumb/1.webp")
echo "GET /docs/BOLT_2024/thumb/1.webp -> $code, $(wc -c <"$WORK/thumb.webp") bytes"
test "$code" = 200
python3 -c "import sys; b = open(sys.argv[1], 'rb').read(12); assert b[:4] == b'RIFF' and b[8:12] == b'WEBP'" "$WORK/thumb.webp"

code=$(post "$WORK/q3.json" "{\"question\": \"$QUESTION\"}")
echo "POST /query -> $code"
test "$code" = 200
python3 - "$WORK/q3.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert d["answer"], d
assert d["citations"] and d["ungrounded_citations"] == [], d
assert d["cited_elements"] and all(e["page"] >= 1 for e in d["cited_elements"]), d
print("answer:", d["answer"][:80], "| cited:", [e["element_id"] for e in d["cited_elements"]])
PY

code=$(post "$WORK/q3.sse" "{\"question\": \"$QUESTION\", \"stream\": true}" -H 'accept: text/event-stream')
echo "POST /query (stream) -> $code"
test "$code" = 200
python3 - "$WORK/q3.sse" <<'PY'
import json, sys
body = open(sys.argv[1], encoding="utf-8").read()
assert "\r" not in body
events = []
for raw in body.split("\n\n"):  # the demo page's own reading (D68)
    ev, data = "message", ""
    for line in raw.split("\n"):
        if line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            data += line[5:].strip()
    if data:
        events.append((ev, json.loads(data)))
names = [e for e, _ in events]
assert names[0] == "status" and names[-1] == "done" and "error" not in names, names
answer = next(d for e, d in events if e == "answer")
assert answer["cited_elements"] and answer["ungrounded_citations"] == [], answer
print("stream:", names)
PY

step "Docker's HEALTHCHECK"
deadline=$((SECONDS + 150))
until [ "$(docker inspect -f '{{.State.Health.Status}}' "$NAME")" = healthy ]; do
  if ((SECONDS >= deadline)); then
    echo "the container never turned healthy"
    docker inspect -f '{{json .State.Health}}' "$NAME"
    exit 1
  fi
  sleep 5
done
echo "container: healthy"

echo
echo "docker smoke test passed"
