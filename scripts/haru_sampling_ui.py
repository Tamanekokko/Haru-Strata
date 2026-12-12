"""Per-browser sampling settings for the official Haru conversation WebUI."""

import contextvars
import ctypes
import dataclasses
import html
import json
import re
import urllib.parse
from pathlib import Path

try:
    from aiohttp import web
except ImportError:  # allow importing validation/constants and --help without aiohttp installed
    web = None


SAMPLING_FIELDS = ("temperature", "top_k", "top_p", "seed", "eop_bias")
_COOKIE = "haru_strata_sampling"
_PAGE = "/sampling-settings"
_REQUEST_SAMPLING = contextvars.ContextVar("haru_request_sampling", default=None)
_NETWORK_PROFILE_PLAYOUT = {
    "internet": {"playout_start_ms": 2000.0 * 3200 / 24000, "catchup_target_ms": 1000.0 * 3200 / 24000 + 100.0, "mic_frames_per_page": 2},
    "local": {"playout_start_ms": 1000.0 * 3200 / 24000, "catchup_target_ms": 60.0, "mic_frames_per_page": 1},
}
_RECORDING_MODES = ("all", "audio", "off")


def validate_sampling(values):
    """Validate values before passing them to the float32/int32/int64 C ABI."""
    for name, value in values.items():
        if name == "temperature" and not (
            value >= 0.0 and 0.0 <= ctypes.c_float(value).value < float("inf")
        ):
            raise ValueError("--temperature must be finite and non-negative in float32")
        if name == "top_k" and not 0 <= value <= (1 << 31) - 1:
            raise ValueError("--top-k must be between 0 and 2147483647")
        if name == "top_p" and not (0.0 < ctypes.c_float(value).value and value <= 1.0):
            raise ValueError("--top-p must be greater than 0 in float32 and at most 1")
        if name == "seed" and value is not None and not 0 <= value <= (1 << 63) - 1:
            raise ValueError("--seed must be between 0 and 9223372036854775807")
        if name == "eop_bias" and not -5.0 <= value <= 5.0:
            raise ValueError("--eop-bias must be between -5 and 5")


def _parse_sampling(values, japanese=False, *, stored=False):
    parsed = {}
    for name in SAMPLING_FIELDS:
        if stored and name == "eop_bias" and name not in values:
            # Keep preferences saved before this field was added.
            continue
        raw = str(values.get(name, "")).strip()
        try:
            if name == "seed" and not raw:
                parsed[name] = None
            else:
                parsed[name] = (int if name in ("top_k", "seed") else float)(raw)
            validate_sampling({name: parsed[name]})
        except (ValueError, OverflowError):
            label = "話し始めやすさ" if japanese and name == "eop_bias" else name.replace("_", "-")
            message = f"{label} の値を確認してください。" if japanese else f"Check the value for {label}."
            raise ValueError(message) from None
    net_raw = str(values.get("network_profile", "")).strip()
    if net_raw:
        if net_raw not in _NETWORK_PROFILE_PLAYOUT:
            message = "接続プロファイルの値を確認してください。" if japanese else "Check the value for network-profile."
            raise ValueError(message)
        parsed["network_profile"] = net_raw
    rec_raw = str(values.get("recording", "")).strip()
    if rec_raw:
        if rec_raw not in _RECORDING_MODES:
            message = "録画設定の値を確認してください。" if japanese else "Check the value for recording."
            raise ValueError(message)
        parsed["recording"] = rec_raw
    return parsed


def _browser_prefs(request):
    try:
        values = json.loads(request.cookies.get(_COOKIE, "null"))
        return _parse_sampling(values, stored=True) if isinstance(values, dict) else {}
    except (ValueError, RecursionError):
        return {}


def _browser_sampling(request):
    return {k: v for k, v in _browser_prefs(request).items() if k in SAMPLING_FIELDS}


def _browser_network_profile(request):
    return _browser_prefs(request).get("network_profile")


def _browser_recording_mode(request):
    mode = _browser_prefs(request).get("recording")
    return mode if mode in _RECORDING_MODES else "all"


def apply_request_sampling(settings):
    apply = _REQUEST_SAMPLING.get()
    return apply(settings) if apply else settings


def _sampling_page(values, japanese, saved=False, reset=False, error=None, startup_network_profile="internet"):
    lang_code = "ja" if japanese else "en"
    title = "詳細設定" if japanese else "Advanced settings"
    description = ("このブラウザで次に始める会話に適用されます（接続プロファイル・録画設定はページ再読み込み後に反映）。" if japanese
                   else "Applies to the next conversation in this browser (reload the page after changing Network profile or Recording).")
    save = "保存" if japanese else "Save"
    reset_label = "起動時の設定に戻す" if japanese else "Use startup defaults"
    hints = (
        ("0 で最も確率の高い候補を選択", "0 ですべての候補を対象にする", "0 より大きく 1 以下", "空欄でランダム",
         "0 が標準。正にすると沈黙時に話し始めやすく、負にすると待ちやすくなります。")
        if japanese else
        ("0 picks the most likely token", "0 includes all tokens", "Greater than 0 and at most 1", "Blank uses a random seed",
         "0 is neutral. Positive values encourage Haru to speak during a pause. Negative values encourage it to wait.")
    )
    labels = ("Temperature", "Top-k", "Top-p", "Seed", "話し始めやすさ" if japanese else "Speech onset bias")
    attrs = (
        'type="number" min="0" step="any" required',
        'type="number" min="0" max="2147483647" step="1" required',
        'type="number" min="0" max="1" step="any" required',
        'type="text" inputmode="numeric" pattern="[0-9]*" maxlength="19"',
        'type="number" min="-5" max="5" step="any" required',
    )
    fields = []
    for name, label, attributes, hint in zip(SAMPLING_FIELDS, labels, attrs, hints):
        value = "" if values.get(name) is None else html.escape(str(values[name]))
        fields.append(f'<label for="{name}">{label}</label>'
                      f'<input id="{name}" name="{name}" value="{value}" {attributes} aria-describedby="{name}-hint">'
                      f'<small id="{name}-hint">{hint}</small>')
    cur_net = str(values.get("network_profile") or "")
    net_label = "接続プロファイル（音切れ対策）" if japanese else "Network profile (buffering)"
    net_hint = (
        f"サーバ起動時: {html.escape(startup_network_profile)}。Tailscale / スマホ / 遠隔接続では「internet」を推奨（音切れ防止）。"
        if japanese else
        f"Server startup: {html.escape(startup_network_profile)}. Use 'internet' over Tailscale, mobile, or remote links to prevent audio dropouts."
    )
    net_opts = [
        ("", f"サーバ起動時の設定（{startup_network_profile}）" if japanese else f"Server default ({startup_network_profile})"),
        ("internet", "internet（Tailscale / リモート推奨・バッファ厚め）" if japanese else "internet (Tailscale / remote — thicker buffer)"),
        ("local", "local（同一PC / 低遅延LAN向け）" if japanese else "local (same-machine localhost / low-jitter LAN)"),
    ]
    opt_html = "".join(
        f'<option value="{html.escape(val)}"{" selected" if cur_net == val else ""}>{html.escape(text)}</option>'
        for val, text in net_opts
    )
    fields.append(
        f'<label for="network_profile">{net_label}</label>'
        f'<select id="network_profile" name="network_profile" aria-describedby="network_profile-hint">{opt_html}</select>'
        f'<small id="network_profile-hint">{net_hint}</small>'
    )
    cur_rec = str(values.get("recording") or "all")
    rec_label = "会話の録画・録音（ブラウザ側）" if japanese else "Conversation recording (browser)"
    rec_hint = (
        "長時間会話でメモリや CPU 負荷を抑えたい場合は「音声のみ」または「オフ」を推奨（ホーム画面の参照音声録音には影響しません）。"
        if japanese else
        "Use 'Audio only' or 'Off' to reduce browser CPU/RAM usage during long calls (does not affect reference voice recording on the home screen)."
    )
    rec_opts = [
        ("all", "音声＋動画（既定）" if japanese else "Audio + Video (default)"),
        ("audio", "音声のみ（軽量・おすすめ）" if japanese else "Audio only (lightweight)"),
        ("off", "オフ（録画・録音しない・最軽量）" if japanese else "Off (no recording — lowest overhead)"),
    ]
    rec_html = "".join(
        f'<option value="{html.escape(val)}"{" selected" if cur_rec == val else ""}>{html.escape(text)}</option>'
        for val, text in rec_opts
    )
    fields.append(
        f'<label for="recording">{rec_label}</label>'
        f'<select id="recording" name="recording" aria-describedby="recording-hint">{rec_html}</select>'
        f'<small id="recording-hint">{rec_hint}</small>'
    )
    status = ""
    if error:
        status = f'<p class="status" role="alert">{html.escape(error)}</p>'
    elif reset:
        status = '<p class="status" role="status">' + ("起動時の設定に戻しました。" if japanese else "Reset to startup defaults.") + "</p>"
    elif saved:
        status = '<p class="status" role="status">' + ("保存しました。" if japanese else "Settings saved.") + "</p>"
    page = f"""<!doctype html>
<html lang="{'ja' if japanese else 'en'}">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} · Haru</title>
<style>
:root {{ color-scheme: light; font: 16px/1.55 system-ui, sans-serif; }}
body {{ margin: 0; padding: clamp(16px, 4vw, 28px); color: CanvasText; background: Canvas; }}
main {{ max-width: 30rem; margin: 0 auto; }}
main > p:first-child {{ margin-block: 0 16px; }}
form {{ display: grid; grid-template-columns: minmax(0, 1fr); gap: 5px; }}
label {{ font-weight: 650; }}
input, select, button {{ font: inherit; padding: 7px 10px; border-radius: 6px; border: 1px solid GrayText; }}
input {{ width: min(100%, 16rem); box-sizing: border-box; }}
select {{ width: 100%; box-sizing: border-box; background: Canvas; color: CanvasText; }}
small {{ margin-bottom: 10px; }}
.actions {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
.primary {{ background: CanvasText; color: Canvas; }}
.status {{ border-inline-start: 3px solid currentColor; padding-inline-start: 10px; }}
</style>
<main>
<p>{description}</p>
{status}
<form method="post" action="{_PAGE}?lang={lang_code}">
<input type="hidden" name="lang" value="{lang_code}">
{''.join(fields)}
<div class="actions">
<button class="primary" type="submit">{save}</button>
<button type="submit" name="reset" value="1" formnovalidate>{reset_label}</button>
</div>
</form>
</main>
</html>"""
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"},
                        status=400 if error else 200)


def build_app_with_sampling(server, defaults, startup_overrides, language, session_settings_cls,
                            startup_network_profile="internet"):
    japanese = language == "ja"
    original_index = server.handle_index
    original_create_session = server.handle_create_session
    original_config = getattr(server, "handle_config", None)
    index_path = Path(server.static_dir) / "index.html"
    label = "詳細設定" if japanese else "Advanced settings"
    btn_label = f"⚙ {label}"
    close = "閉じる" if japanese else "Close"
    panel = (
        '<style>'
        '#haru-advanced-tab{position:fixed;top:12px;right:16px;z-index:20;padding:8px 16px;'
        'border:1px solid #111827;border-radius:999px;color:#ffffff;background:#111827;'
        'box-shadow:0 2px 10px rgb(0 0 0 / .18);font:600 14px/1.4 system-ui,sans-serif;cursor:pointer}'
        '#haru-advanced-tab:hover{background:#1f2937}'
        '#haru-advanced{box-sizing:border-box;width:min(32rem,calc(100% - 24px));'
        'height:min(48rem,calc(100% - 24px));max-height:none;padding:0;border:1px solid GrayText;'
        'border-radius:14px;color:CanvasText;background:Canvas;font:16px/1.5 system-ui,sans-serif}'
        '#haru-advanced[open]{display:flex;flex-direction:column}'
        '#haru-advanced::backdrop{background:rgb(0 0 0 / .35)}'
        '#haru-advanced header{display:flex;align-items:center;justify-content:space-between;'
        'gap:12px;padding:12px 18px;border-bottom:1px solid GrayText}'
        '#haru-advanced button{font:inherit;padding:3px 10px;cursor:pointer}'
        '#haru-advanced iframe{border:0;width:100%;flex:1;min-height:0}'
        '</style>'
        f'<button type="button" id="haru-advanced-tab" aria-haspopup="dialog" aria-controls="haru-advanced">{btn_label}</button>'
        '<dialog id="haru-advanced" aria-labelledby="haru-advanced-title">'
        f'<header><strong id="haru-advanced-title">{label}</strong>'
        f'<form method="dialog"><button id="haru-advanced-close" autofocus>{close}</button></form></header>'
        f'<iframe title="{label}" data-src="{_PAGE}"></iframe></dialog>'
        '<script>(()=>{const tab=document.getElementById("haru-advanced-tab");'
        'const panel=document.getElementById("haru-advanced");'
        'const titleEl=document.getElementById("haru-advanced-title");'
        'const closeBtn=document.getElementById("haru-advanced-close");'
        'const frame=panel.querySelector("iframe");'
        f'const defJa={"true" if japanese else "false"};'
        'const setText=(el,v)=>{if(el&&el.textContent!==v)el.textContent=v;};'
        'const detectJa=()=>{for(const s of document.querySelectorAll("#root select")){'
        'if(s.querySelector("option[value=\\"ja\\"]")&&s.querySelector("option[value=\\"en\\"]"))return s.value==="ja";}'
        'return defJa;};'
        'const syncLang=()=>{const ja=detectJa();const l=ja?"詳細設定":"Advanced settings";'
        'setText(tab,"⚙ "+l);setText(titleEl,l);setText(closeBtn,ja?"閉じる":"Close");'
        'if(frame.title!==l)frame.title=l;'
        'const lc=ja?"ja":"en";if(frame.dataset.lang!==lc)frame.dataset.lang=lc;};'
        'const sync=()=>{const inConv=!!document.querySelector("#root canvas[width=\\"1080\\"]");'
        'if(tab.hidden!==inConv)tab.hidden=inConv;'
        'if(inConv&&panel.open)panel.close();syncLang();};'
        'let queued=false;const sched=()=>{if(queued)return;queued=true;'
        'requestAnimationFrame(()=>{queued=false;sync();});};'
        'const root=document.getElementById("root");'
        'if(root)new MutationObserver(sched).observe(root,{childList:true,subtree:true});'
        'document.body.addEventListener("change",sched,true);sync();'
        'tab.addEventListener("click",()=>{syncLang();'
        'frame.src=frame.dataset.src+"?lang="+(frame.dataset.lang||"en");panel.showModal();});'
        'frame.addEventListener("load",()=>frame.contentDocument?.addEventListener("keydown",event=>{'
        'if(event.key==="Escape"&&panel.open){event.preventDefault();panel.close();}}));'
        '})();</script>'
    )
    settings_with_bias = dataclasses.make_dataclass(
        "StrataSessionSettings", [("eop_bias", float, dataclasses.field(default=0.0))],
        bases=(session_settings_cls,),
    )

    def _recorder_shim(rec_mode: str) -> str:
        return (
            '<script>(()=>{'
            f'const MODE={json.dumps(rec_mode)};'
            'const N=window.MediaRecorder;if(!N)return;'
            'const ok=N.isTypeSupported?N.isTypeSupported.bind(N):null;'
            'const hasAacMp4=!!(ok&&ok("video/mp4;codecs=avc1,mp4a.40.2"));'
            'const hasWebm=!!(ok&&(ok("video/webm;codecs=h264,opus")||ok("video/webm;codecs=vp8,opus")||ok("video/webm")));'
            'function noopRec(){'
            'const r={state:"inactive",mimeType:"",ondataavailable:null,onstop:null,onerror:null,'
            'start(){this.state="recording";},'
            'stop(){if(this.state==="inactive")return;this.state="inactive";},'
            'pause(){},resume(){},requestData(){},addEventListener(){},removeEventListener(){}};'
            'return r;}'
            'function R(stream,options){'
            'const o=options?{...options}:{};'
            'const isV=(typeof o.mimeType==="string"&&o.mimeType.startsWith("video/"))||'
            '(stream&&typeof stream.getVideoTracks==="function"&&stream.getVideoTracks().length>0);'
            'if(isV&&(MODE==="audio"||MODE==="off"))return noopRec();'
            'let s=stream;const cl=[];'
            'if(isV&&stream&&typeof stream.getVideoTracks==="function"&&typeof stream.getAudioTracks==="function"){'
            'const vt=stream.getVideoTracks();'
            'const at=stream.getAudioTracks().map(t=>{const c=t.clone();cl.push(c);return c;});'
            's=new MediaStream([...vt,...at]);'
            'if(!o.videoBitsPerSecond||o.videoBitsPerSecond>2500000)o.videoBitsPerSecond=2500000;'
            'if(o.mimeType==="video/webm"&&ok){'
            'if(ok("video/webm;codecs=h264,opus"))o.mimeType="video/webm;codecs=h264,opus";'
            'else if(ok("video/webm;codecs=vp8,opus"))o.mimeType="video/webm;codecs=vp8,opus";'
            '}'
            '}'
            'const r=new N(s,o);'
            'if(!isV&&MODE==="off"){'
            'let muted=false;const os=r.start.bind(r),op=r.stop.bind(r);'
            'r.start=ts=>{if(document.querySelector("#root canvas[width=\\"1080\\"]")){muted=true;return;}muted=false;return os(ts);};'
            'r.stop=()=>{if(muted){muted=false;return;}return op();};'
            '}'
            'if(isV&&cl.length){'
            'r.addEventListener("stop",()=>{for(const t of cl){try{t.stop();}catch(_){}}});'
            '}'
            'return r;'
            '}'
            'R.prototype=N.prototype;'
            'R.isTypeSupported=m=>{'
            'if(!ok)return false;'
            'if((hasAacMp4||hasWebm)&&typeof m==="string"){'
            'if(/^video\\/mp4\\b/i.test(m)&&/\\bopus\\b/i.test(m))return false;'
            'if(/^video\\/mp4$/i.test(m)&&!hasAacMp4&&hasWebm)return false;'
            '}'
            'return ok(m);'
            '};'
            'window.MediaRecorder=R;'
            '})();</script>'
        )

    index_source = index_path.read_text(encoding="utf-8") if index_path.is_file() else None

    async def handle_index(request):
        if index_source is None:
            return await original_index(request)
        shim = _recorder_shim(_browser_recording_mode(request))
        page, head_inserted = re.subn(r"</head\s*>", lambda match: shim + match[0],
                                      index_source, count=1, flags=re.IGNORECASE)
        if not head_inserted:
            page = shim + page
        page, body_inserted = re.subn(r"</body\s*>", lambda match: panel + match[0],
                                      page, count=1, flags=re.IGNORECASE)
        if not body_inserted:
            page += panel
        return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-cache"})

    async def handle_config(request):
        response = await original_config(request)
        net = _browser_network_profile(request)
        if net in _NETWORK_PROFILE_PLAYOUT and response.status == 200 and response.text:
            try:
                cfg = json.loads(response.text)
                if isinstance(cfg, dict):
                    cfg["playout"] = dict(_NETWORK_PROFILE_PLAYOUT[net])
                    return web.json_response(cfg, headers={"Cache-Control": "no-store"})
            except ValueError:
                pass
        return response

    async def handle_create_session(request):
        overrides = {**startup_overrides, **_browser_sampling(request)}

        def apply(settings):
            if "eop_bias" in overrides and not isinstance(settings, settings_with_bias):
                fields = {field.name: getattr(settings, field.name) for field in dataclasses.fields(settings)}
                return settings_with_bias(**(fields | overrides))
            return dataclasses.replace(settings, **overrides)

        token = _REQUEST_SAMPLING.set(apply if overrides else None)
        try:
            response = await original_create_session(request)
        finally:
            _REQUEST_SAMPLING.reset(token)
        # The upstream handler may prepare the conversation before returning. If it did
        # not, carry the same settings into the later WebSocket or WebRTC request.
        if overrides and response.status == 200:
            session_id = json.loads(response.text)["id"]
            settings = server.sessions.get(session_id)
            if settings is not None:
                server.sessions[session_id] = apply(settings)
        return response

    def _req_is_japanese(request, form=None) -> bool:
        raw_lang = (form.get("lang") if form else None) or request.query.get("lang")
        if raw_lang == "ja":
            return True
        if raw_lang == "en":
            return False
        return japanese

    async def get_settings(request):
        req_ja = _req_is_japanese(request)
        return _sampling_page(
            {**defaults, **_browser_prefs(request)},
            req_ja,
            saved=request.query.get("saved") == "1",
            reset=request.query.get("reset") == "1",
            startup_network_profile=startup_network_profile,
        )

    async def save_settings(request):
        if request.headers.get("Sec-Fetch-Site") == "cross-site":
            raise web.HTTPForbidden()
        origin = request.headers.get("Origin")
        if origin and origin not in (f"http://{request.host}", f"https://{request.host}"):
            raise web.HTTPForbidden()
        if request.content_type != "application/x-www-form-urlencoded":
            raise web.HTTPUnsupportedMediaType()
        if request.content_length is not None and request.content_length > 4096:
            raise web.HTTPRequestEntityTooLarge(max_size=4096, actual_size=request.content_length)
        buf = bytearray()
        while len(buf) <= 4096:
            chunk = await request.content.read(4097 - len(buf))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) > 4096:
            raise web.HTTPRequestEntityTooLarge(max_size=4096, actual_size=len(buf))
        try:
            parsed_qs = urllib.parse.parse_qs(buf.decode("utf-8"), keep_blank_values=True)
        except UnicodeDecodeError:
            raise web.HTTPBadRequest(text="invalid UTF-8 form body") from None
        form = {key: vals[-1] for key, vals in parsed_qs.items()}
        req_ja = _req_is_japanese(request, form)
        lang_suffix = f"&lang={'ja' if req_ja else 'en'}" if (form.get("lang") or request.query.get("lang")) else ""
        if form.get("reset") == "1":
            response = web.HTTPSeeOther(location=f"{_PAGE}?reset=1{lang_suffix}")
            response.del_cookie(_COOKIE, path="/")
        else:
            try:
                values = _parse_sampling(form, req_ja)
            except ValueError as exc:
                return _sampling_page(form, req_ja, error=str(exc), startup_network_profile=startup_network_profile)
            response = web.HTTPSeeOther(location=f"{_PAGE}?saved=1{lang_suffix}")
            # Store decimal strings so 64-bit seeds round-trip without JavaScript precision loss.
            cookie = json.dumps({key: "" if value is None else str(value) for key, value in values.items()})
            is_secure = request.secure or request.headers.get("X-Forwarded-Proto", "").split(",")[0].strip().lower() == "https"
            response.set_cookie(_COOKIE, cookie, path="/", max_age=30 * 86400, httponly=True,
                                samesite="Lax", secure=is_secure)
        raise response

    server.handle_index = handle_index
    if original_config is not None:
        server.handle_config = handle_config
    server.handle_create_session = handle_create_session
    app = server.build_app()
    app.router.add_get(_PAGE, get_settings)
    app.router.add_post(_PAGE, save_settings)
    return app
