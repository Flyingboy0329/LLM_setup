#!/data/data/com.termux/files/usr/bin/bash
exec > >(tee /sdcard/dc-bot/setup.log) 2>&1
set -e

echo "========================================"
echo "  Galaxy A8+ 24/7 Discord Bot 安裝精靈"
echo "========================================"

echo "[1/4] 啟用防休眠鎖 (termux-wake-lock)..."
termux-wake-lock || true

echo "[2/4] 更新 OpenSSL 與安裝 Node.js LTS (首次約 30-90 秒)..."
export DEBIAN_FRONTEND=noninteractive
pkg update -y
yes N | apt-get upgrade -y -o Dpkg::Options::="--force-confold" || true
yes N | apt-get install -y -o Dpkg::Options::="--force-confold" openssl nodejs-lts || pkg install -y openssl nodejs-lts

echo "[3/4] 同步 Bot 檔案到 Termux 內部空間 ~/dc-bot ..."
mkdir -p "$HOME/dc-bot"
cp /sdcard/dc-bot/package.json "$HOME/dc-bot/"
cp /sdcard/dc-bot/bot.mjs "$HOME/dc-bot/"
cp /sdcard/dc-bot/builtin_tools.mjs "$HOME/dc-bot/"
if [ -f /sdcard/dc-bot/config.json ]; then
  cp /sdcard/dc-bot/config.json "$HOME/dc-bot/config.json"
fi

cd "$HOME/dc-bot"
if [ ! -d "node_modules/discord.js" ]; then
  echo "[4/4] 安裝 discord.js..."
  npm install --no-audit --no-fund
else
  echo "[4/4] discord.js 已存在，跳過安裝。"
fi

cat > "$HOME/start_bot.sh" << 'EOF'
#!/data/data/com.termux/files/usr/bin/bash
termux-wake-lock || true
cd "$HOME/dc-bot"
while true; do
  echo "[$(date '+%H:%M:%S')] 啟動 Galaxy A8+ Discord Bot..." | tee -a /sdcard/dc-bot/bot.log
  node bot.mjs 2>&1 | tee -a /sdcard/dc-bot/bot.log
  echo "[$(date '+%H:%M:%S')] Bot 已中斷，5 秒後自動重啟 (按 Ctrl+C 停止)..." | tee -a /sdcard/dc-bot/bot.log
  sleep 5
done
EOF
chmod +x "$HOME/start_bot.sh"

echo ""
echo "✅ 安裝完成！現在直接啟動 24/7 自動守護模式..."
exec "$HOME/start_bot.sh"
