#!/usr/bin/env bash
# 稳健并行分段下载器: ./parallel_fetch.sh <URL> <输出文件> [并行数]
# 每段独立重试直到大小正确; 可重复运行(断点续传: 已完成的段跳过)
set -u
URL="$1"; OUT="$2"; N="${3:-16}"

LEN=$(curl -sIL -m 30 "$URL" | grep -i content-length | tail -1 | tr -dc '0-9')
if [[ -z "$LEN" || "$LEN" -lt 1000 ]]; then echo "[E] 无法获取文件大小"; exit 1; fi
echo "[i] 大小: $LEN bytes, 并行: $N"

CHUNK=$(( (LEN + N - 1) / N ))
TMP="${OUT}.parts"
mkdir -p "$TMP"

fetch_part() {
    local i=$1 START=$2 END=$3 EXPECT=$((END - START + 1))
    local F="$TMP/part_$i"
    for attempt in $(seq 1 50); do
        local SZ=0
        [[ -f "$F" ]] && SZ=$(stat -c%s "$F")
        [[ "$SZ" -eq "$EXPECT" ]] && return 0
        # 从断点继续: 计算剩余Range
        local FROM=$((START + SZ))
        curl -sL -m 0 --connect-timeout 20 --speed-limit 10000 --speed-time 60 \
            -r "$FROM-$END" -o - "$URL" >> "$F" 2>/dev/null
        sleep 2
    done
    return 1
}

pids=()
for i in $(seq 0 $((N-1))); do
    START=$((i * CHUNK)); END=$((START + CHUNK - 1))
    [[ $END -ge $LEN ]] && END=$((LEN - 1))
    [[ $START -ge $LEN ]] && break
    fetch_part "$i" "$START" "$END" &
    pids+=($!)
done

fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
[[ $fail -ne 0 ]] && { echo "[E] 部分段下载失败, 重跑本脚本可续传"; exit 1; }

: > "$OUT"
for i in $(seq 0 $((N-1))); do
    [[ -f "$TMP/part_$i" ]] && cat "$TMP/part_$i" >> "$OUT"
done
ACTUAL=$(stat -c%s "$OUT")
if [[ "$ACTUAL" == "$LEN" ]]; then
    rm -rf "$TMP"; echo "[OK] $OUT ($ACTUAL bytes) 校验通过"
else
    echo "[E] 大小不匹配: $ACTUAL != $LEN"; exit 1
fi
