const API = "https://gateway.polymarket.us";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    if (url.pathname === "/") {
      return new Response(PAGE, {
        headers: { "content-type": "text/html;charset=UTF-8" }
      });
    }

        if (url.pathname === "/api/markets") {
      try {
        const queries = ["BTC", "bitcoin", "BTC Up or Down", "Bitcoin Up or Down", "BTC 15m"];
        const results = await Promise.all(queries.map(async q => {
          try {
            const r = await fetch(
              API + "/v1/search?query=" + encodeURIComponent(q) + "&limit=100"
            );
            if (!r.ok) return { events: [] };
            return await r.json();
          } catch {
            return { events: [] };
          }
        }));

        const eventMap = new Map();
        for (const result of results) {
          for (const event of (result.events || result.data?.events || [])) {
            const key = event.slug || event.ticker || event.id;
            if (key) eventMap.set(key, event);
          }
        }

        const events = [...eventMap.values()];
        const markets = events.flatMap(event =>
          (event.markets || []).map(market => ({ ...market, event }))
        );

        const now = Date.now();
        const candidates = markets.map(market => {
          const words = [
            market.question, market.title, market.slug, market.ticker,
            market.symbol, market.seriesTicker, market.description,
            market.event?.title, market.event?.slug, market.event?.ticker
          ].filter(Boolean).join(" ").toLowerCase();

          const terms = market.assetPriceTerms || {};
          const start = Date.parse(terms.windowStart || market.startDate || "");
          const end = Date.parse(terms.windowEnd || market.endDate || "");
          const duration = Number.isFinite(start) && Number.isFinite(end) && start && end
            ? (end - start) / 1000 : 0;

          const status = [
            market.status, market.state, market.marketStatus,
            market.event?.status
          ].filter(Boolean).join(" ").toUpperCase();

          const validBTC = words.includes("btc") || words.includes("bitcoin");
          const valid15m =
            /15\s*m|15[- ]?min|15[- ]?minute/.test(words) ||
            (duration >= 600 && duration <= 1200);
          const active =
            market.active !== false &&
            market.closed !== true &&
            market.archived !== true &&
            !/CLOSED|SETTLED|RESOLVED|ARCHIVED|EXPIRED/.test(status);

          return { market, start, end, validBTC, valid15m, active };
        }).filter(item =>
          item.validBTC && item.valid15m && item.active && item.market.slug
        );

        candidates.sort((a, b) => {
          const aNow = (!a.start || a.start <= now) && (!a.end || a.end > now);
          const bNow = (!b.start || b.start <= now) && (!b.end || b.end > now);
          if (aNow !== bNow) return aNow ? -1 : 1;
          return (a.end || Infinity) - (b.end || Infinity);
        });

        return Response.json(candidates.map(({ market }) => ({
          slug: market.slug,
          title: market.question || market.title || market.slug,
          event: market.event?.title || "",
          state: market.state || market.status || market.marketStatus || "OPEN",
          start: market.assetPriceTerms?.windowStart || market.startDate || null,
          end: market.assetPriceTerms?.windowEnd || market.endDate || null
        })));
      } catch (e) {
        return Response.json({ error: e.message }, { status: 500 });
      }
    }
    if (url.pathname === "/api/status") {
      const position = await env.BTC_ALERTS.get("position", "json");
      return Response.json(position || { active: false });
    }

    if (url.pathname === "/api/position" && request.method === "POST") {
      if (request.headers.get("x-control-token") !== env.CONTROL_TOKEN) {
        return Response.json({ error: "Incorrect control token" }, { status: 401 });
      }

      const body = await request.json();
      const entry = Number(body.entryCents);
      const target = Number(body.targetCents);
      const retrace = Number(body.retraceCents || 5);

      if (!body.slug || !["UP", "DOWN"].includes(body.side) ||
          !Number.isFinite(entry) || !Number.isFinite(target) ||
          entry <= 0 || entry >= 100 || target <= 0 || target >= 100 ||
          target <= entry || retrace < 1 || retrace > 30) {
        return Response.json({ error: "Check the market and price values." }, { status: 400 });
      }

      const position = {
        active: true,
        slug: body.slug,
        title: body.title || body.slug,
        side: body.side,
        entryCents: entry,
        targetCents: target,
        retraceCents: retrace,
        peakCents: 0,
        targetAlerted: false,
        retraceAlerted: false,
        entryAlerted: false,
        createdAt: new Date().toISOString()
      };

      await env.BTC_ALERTS.put("position", JSON.stringify(position));
      return Response.json({ ok: true, position });
    }

    if (url.pathname === "/api/clear" && request.method === "POST") {
      if (request.headers.get("x-control-token") !== env.CONTROL_TOKEN) {
        return Response.json({ error: "Incorrect control token" }, { status: 401 });
      }
      await env.BTC_ALERTS.delete("position");
      return Response.json({ ok: true });
    }

    return new Response("BTC profit monitor is running.");
  },

  async scheduled(event, env, ctx) {
    ctx.waitUntil(checkPosition(env));
  }
};

function cents(value) {
  if (value === null || value === undefined) return null;
  let n = Number(value);
  if (!Number.isFinite(n)) return null;
  if (n > 1 && n <= 100) n = n / 100;
  return n * 100;
}

async function sendAlert(env, title, message) {
  if (!env.NTFY_TOPIC) return;
  await fetch("https://ntfy.sh/" + env.NTFY_TOPIC, {
    method: "POST",
    headers: {
      "Title": title,
      "Priority": "high",
      "Tags": "chart_with_upwards_trend"
    },
    body: message
  });
}

async function checkPosition(env) {
  const p = await env.BTC_ALERTS.get("position", "json");
  if (!p || !p.active) return;

  try {
    const r = await fetch(
      API + "/v1/markets/" + encodeURIComponent(p.slug) + "/bbo"
    );
    if (!r.ok) throw new Error("Market quote request failed: " + r.status);

    const result = await r.json();
    const data = result.marketData || result;
    const bid = cents(data.bestBid?.value);
    const ask = cents(data.bestAsk?.value);

    if (bid === null || ask === null) return;

    // UP sells at the YES bid.
    // DOWN sells at the complementary bid: 1 minus the YES ask.
    const sellCents = p.side === "UP" ? bid : 100 - ask;

    if (!Number.isFinite(sellCents) || sellCents < 0 || sellCents > 100) return;

    p.lastBidCents = Math.round(sellCents * 10) / 10;
    p.lastChecked = new Date().toISOString();
    p.marketState = data.state || "UNKNOWN";

    if (sellCents > p.peakCents) p.peakCents = sellCents;

    if (sellCents >= p.targetCents && !p.targetAlerted) {
      p.targetAlerted = true;
      await sendAlert(
        env,
        "BTC PROFIT TARGET REACHED",
        p.side + " sell bid is about " + sellCents.toFixed(1) +
        "¢. Your target was " + p.targetCents +
        "¢. Review your Polymarket order manually."
      );
    }

    if (!p.retraceAlerted &&
        p.peakCents - sellCents >= p.retraceCents &&
        sellCents > p.entryCents) {
      p.retraceAlerted = true;
      await sendAlert(
        env,
        "BTC PROFIT RETRACEMENT",
        p.side + " sell bid has fallen " +
        (p.peakCents - sellCents).toFixed(1) +
        "¢ from its tracked high. Current bid: " +
        sellCents.toFixed(1) + "¢. Review your position."
      );
    }

    if (!p.entryAlerted && sellCents <= p.entryCents) {
      p.entryAlerted = true;
      await sendAlert(
        env,
        "BTC POSITION BACK TO ENTRY",
        p.side + " sell bid is now about " +
        sellCents.toFixed(1) + "¢, at or below your " +
        p.entryCents + "¢ entry. Review your position."
      );
    }

    await env.BTC_ALERTS.put("position", JSON.stringify(p));
  } catch (e) {
    await env.BTC_ALERTS.put("lastError", JSON.stringify({
      message: e.message,
      time: new Date().toISOString()
    }));
  }
}

const PAGE = `<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>BTC Profit Monitor</title>
<style>
body{font-family:Arial;background:#101820;color:#fff;padding:18px;max-width:600px;margin:auto}
h2{margin-top:8px}label{display:block;margin-top:16px;color:#cbd5e1}
input,select,button{box-sizing:border-box;width:100%;padding:13px;margin-top:7px;border-radius:8px;font-size:16px}
input,select{background:#263442;color:white;border:1px solid #526273}
button{background:#16a36a;color:white;border:0;font-weight:bold}
.secondary{background:#425466;margin-top:10px}
#status{background:#263442;padding:14px;border-radius:8px;margin-top:18px;white-space:pre-wrap}
small{color:#b8c4cf}
</style>
</head>
<body>
<h2>BTC 15-Minute Profit Monitor</h2>
<small>Read-only market monitoring. No orders are placed or sold.</small>

<label>Private control token</label>
<input id="token" type="password" placeholder="Your Cloudflare CONTROL_TOKEN">

<button onclick="searchMarkets()">Find active BTC 15-minute markets</button>

<label>Market</label>
<select id="market">
<option value="">Search for markets first</option>
</select>

<label>Position side</label>
<select id="side">
<option>UP</option>
<option>DOWN</option>
</select>

<label>Your entry price (cents)</label>
<input id="entry" type="number" min="1" max="99" value="30">

<label>Your profit target (cents)</label>
<input id="target" type="number" min="1" max="99" value="75">

<label>Alert if bid falls this many cents from its high</label>
<input id="retrace" type="number" min="1" max="30" value="5">

<button onclick="savePosition()">Start monitoring this position</button>
<button class="secondary" onclick="loadStatus()">Refresh position status</button>
<button class="secondary" onclick="clearPosition()">Stop monitoring</button>

<div id="status">No position loaded yet.</div>

<script>
const statusBox = document.getElementById("status");

async function searchMarkets(){
  statusBox.textContent = "Searching Polymarket US...";
  try{
    const r = await fetch("/api/markets");
    const data = await r.json();
    if(!Array.isArray(data)) throw new Error(data.error || "Search failed");
    const menu = document.getElementById("market");
    menu.innerHTML = "";
    data.forEach(m=>{
      const o = document.createElement("option");
      o.value = m.slug;
      o.textContent = m.title + " — " + m.slug;
      o.dataset.title = m.title;
      menu.appendChild(o);
    });
    statusBox.textContent = data.length
      ? "Found " + data.length + " matching active market(s). Select the exact current 15-minute market."
      : "No matching market found. Try again shortly.";
  }catch(e){statusBox.textContent = "Search error: " + e.message;}
}

async function savePosition(){
  const menu = document.getElementById("market");
  const option = menu.options[menu.selectedIndex];
  if(!menu.value){statusBox.textContent="Search for and select a market first.";return;}
  try{
    const r = await fetch("/api/position",{
      method:"POST",
      headers:{
        "content-type":"application/json",
        "x-control-token":document.getElementById("token").value
      },
      body:JSON.stringify({
        slug:menu.value,
        title:option.dataset.title || option.textContent,
        side:document.getElementById("side").value,
        entryCents:Number(document.getElementById("entry").value),
        targetCents:Number(document.getElementById("target").value),
        retraceCents:Number(document.getElementById("retrace").value)
      })
    });
    const data = await r.json();
    if(!r.ok) throw new Error(data.error || "Could not save position");
    statusBox.textContent="Monitoring started. The Worker will check on its scheduled timer.\\n\\n" + JSON.stringify(data.position,null,2);
  }catch(e){statusBox.textContent="Error: " + e.message;}
}

async function loadStatus(){
  try{
    const r=await fetch("/api/status");
    const data=await r.json();
    statusBox.textContent=JSON.stringify(data,null,2);
  }catch(e){statusBox.textContent="Error: "+e.message;}
}

async function clearPosition(){
  if(!confirm("Stop monitoring this position?")) return;
  try{
    const r=await fetch("/api/clear",{
      method:"POST",
      headers:{"x-control-token":document.getElementById("token").value}
    });
    const data=await r.json();
    if(!r.ok) throw new Error(data.error || "Could not stop");
    statusBox.textContent="Monitoring stopped.";
  }catch(e){statusBox.textContent="Error: "+e.message;}
}

loadStatus();
</script>
</body>
</html>`;
