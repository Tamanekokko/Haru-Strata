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
    return parsed


def _browser_sampling(request):
    try:
        values = json.loads(request.cookies.get(_COOKIE, "null"))
        return _parse_sampling(values, stored=True) if isinstance(values, dict) else {}
    except (ValueError, RecursionError):
        return {}


def apply_request_sampling(settings):
    apply = _REQUEST_SAMPLING.get()
    return apply(settings) if apply else settings


def _sampling_page(values, japanese, saved=False, reset=False, error=None):
    title = "詳細設定" if japanese else "Advanced settings"
    description = ("このブラウザで次に始める会話に適用されます。" if japanese
                   else "Applies to the next conversation you start in this browser.")
    save = "保存" if japanese else "Save"
    reset = "起動時の設定に戻す" if japanese else "Use startup defaults"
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
input, button {{ font: inherit; padding: 7px 10px; border-radius: 6px; border: 1px solid GrayText; }}
input {{ width: min(100%, 16rem); box-sizing: border-box; }}
small {{ margin-bottom: 10px; }}
.actions {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }}
.primary {{ background: CanvasText; color: Canvas; }}
.status {{ border-inline-start: 3px solid currentColor; padding-inline-start: 10px; }}
</style>
<main>
<p>{description}</p>
{status}
<form method="post" action="{_PAGE}">
{''.join(fields)}
<div class="actions">
<button class="primary" type="submit">{save}</button>
<button type="submit" name="reset" value="1" formnovalidate>{reset}</button>
</div>
</form>
</main>
</html>"""
    return web.Response(text=page, content_type="text/html", headers={"Cache-Control": "no-store"},
                        status=400 if error else 200)


def build_app_with_sampling(server, defaults, startup_overrides, language, session_settings_cls):
    japanese = language == "ja"
    original_index = server.handle_index
    original_create_session = server.handle_create_session
    index_path = Path(server.static_dir) / "index.html"
    label = "詳細設定" if japanese else "Advanced settings"
    close = "閉じる" if japanese else "Close"
    panel = (
        '<style>'
        '#haru-advanced-tab{position:fixed;right:12px;bottom:0;z-index:9;padding:8px 14px;'
        'border:1px solid GrayText;border-bottom:0;border-radius:10px 10px 0 0;'
        'color:CanvasText;background:Canvas;font:600 14px/1.5 system-ui,sans-serif;cursor:pointer}'
        '#haru-advanced{box-sizing:border-box;width:min(32rem,calc(100% - 24px));'
        'height:min(46rem,calc(100% - 24px));max-height:none;padding:0;border:1px solid GrayText;'
        'border-radius:14px;color:CanvasText;background:Canvas;font:16px/1.5 system-ui,sans-serif}'
        '#haru-advanced[open]{display:flex;flex-direction:column}'
        '#haru-advanced::backdrop{background:rgb(0 0 0 / .35)}'
        '#haru-advanced header{display:flex;align-items:center;justify-content:space-between;'
        'gap:12px;padding:12px 18px;border-bottom:1px solid GrayText}'
        '#haru-advanced button{font:inherit;padding:3px 10px;cursor:pointer}'
        '#haru-advanced iframe{border:0;width:100%;flex:1;min-height:0}'
        '</style>'
        f'<button type="button" id="haru-advanced-tab" aria-haspopup="dialog" aria-controls="haru-advanced">{label}</button>'
        '<dialog id="haru-advanced" aria-labelledby="haru-advanced-title">'
        f'<header><strong id="haru-advanced-title">{label}</strong>'
        f'<form method="dialog"><button autofocus>{close}</button></form></header>'
        f'<iframe title="{label}" data-src="{_PAGE}"></iframe></dialog>'
        '<script>(()=>{const tab=document.getElementById("haru-advanced-tab");'
        'const panel=document.getElementById("haru-advanced");'
        'const frame=panel.querySelector("iframe");'
        'tab.addEventListener("click",()=>{frame.src=frame.dataset.src;panel.showModal();});'
        'frame.addEventListener("load",()=>frame.contentDocument?.addEventListener("keydown",event=>{'
        'if(event.key==="Escape"&&panel.open){event.preventDefault();panel.close();}}));'
        '})();</script>'
    )
    settings_with_bias = dataclasses.make_dataclass(
        "StrataSessionSettings", [("eop_bias", float, dataclasses.field(default=0.0))],
        bases=(session_settings_cls,),
    )
    index_html = None
    if index_path.is_file():
        source = index_path.read_text(encoding="utf-8")
        index_html, inserted = re.subn(r"</body\s*>", lambda match: panel + match[0],
                                       source, count=1, flags=re.IGNORECASE)
        if not inserted:
            index_html += panel

    async def handle_index(request):
        if index_html is None:
            return await original_index(request)
        return web.Response(text=index_html, content_type="text/html", headers={"Cache-Control": "no-cache"})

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

    async def get_settings(request):
        return _sampling_page(
            {**defaults, **_browser_sampling(request)},
            japanese,
            saved=request.query.get("saved") == "1",
            reset=request.query.get("reset") == "1",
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
        raw = await request.content.read(4097)
        if len(raw) > 4096:
            raise web.HTTPRequestEntityTooLarge(max_size=4096, actual_size=len(raw))
        try:
            parsed_qs = urllib.parse.parse_qs(raw.decode("utf-8"), keep_blank_values=True)
        except UnicodeDecodeError:
            raise web.HTTPBadRequest(text="invalid UTF-8 form body") from None
        form = {key: vals[-1] for key, vals in parsed_qs.items()}
        if form.get("reset") == "1":
            response = web.HTTPSeeOther(location=f"{_PAGE}?reset=1")
            response.del_cookie(_COOKIE, path="/")
        else:
            try:
                values = _parse_sampling(form, japanese)
            except ValueError as exc:
                return _sampling_page(form, japanese, error=str(exc))
            response = web.HTTPSeeOther(location=f"{_PAGE}?saved=1")
            # Store decimal strings so 64-bit seeds round-trip without JavaScript precision loss.
            cookie = json.dumps({key: "" if value is None else str(value) for key, value in values.items()})
            response.set_cookie(_COOKIE, cookie, path="/", max_age=30 * 86400, httponly=True,
                                samesite="Lax", secure=request.secure)
        raise response

    server.handle_index = handle_index
    server.handle_create_session = handle_create_session
    app = server.build_app()
    app.router.add_get(_PAGE, get_settings)
    app.router.add_post(_PAGE, save_settings)
    return app
