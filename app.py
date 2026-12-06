from __future__ import annotations

import time
import threading
import streamlit as st

from ml_model import (
    DATA_PATH, FEATURES, FEATURE_LABELS, predict_probability,
    recommendations, risk_band, train_and_evaluate,
)

CSS = r"""
<style>
:root{
--bg:#F5F5F7;--surface:#FFFFFF;--fill:#EEEEF1;--sep:#E5E5EA;
--t1:#1D1D1F;--t2:#6E6E73;--t3:#8E8E93;--ph:#C7C7CC;
--acc:#0071E3;--acc-p:#0062C4;--acc-t:#E8F1FC;--ring:rgba(0,113,227,.35);
--btn-off-bg:#E5E5EA;--btn-off-t:#AEAEB2;
--low:#34C759;--low-t:#1F8A4C;--low-bg:#E8F6EE;
--mod:#FF9F0A;--mod-t:#A35F00;--mod-bg:#FFF3DC;
--high:#FF453A;--high-t:#D9382C;--high-bg:#FDECEA;
--neu:#8E8E93;--neu-t:#636366;--neu-bg:#F2F2F7;
--err-glow:rgba(255,69,58,.18);
--sh1:0 1px 2px rgba(0,0,0,.04),0 8px 28px rgba(0,0,0,.06);
--sh2:0 12px 40px rgba(0,0,0,.14);--sh-knob:0 2px 10px rgba(0,0,0,.28);
--sh-thumb:0 1px 6px rgba(0,0,0,.3);--sh-seg:0 2px 8px rgba(0,0,0,.12);
--r-chip:12px;--r-bar:18px;--r-card:24px;--r-btn:28px;--r-pill:999px;
--s1:4px;--s2:8px;--s3:16px;--s4:24px;--s5:32px;--s6:48px;--s7:72px;
--font:-apple-system,BlinkMacSystemFont,"SF Pro Display","SF Pro Text","Noto Sans","Liberation Sans",sans-serif;
--font-ar:"SF Arabic","Geeza Pro","Noto Sans Arabic","Noto Sans",sans-serif;
--spring:cubic-bezier(.34,1.56,.64,1);--out:cubic-bezier(.22,1,.36,1);
--inout:cubic-bezier(.65,0,.35,1);--count:cubic-bezier(.16,1,.3,1);
}
.stApp{background:var(--bg);color:var(--t1);font-family:var(--font)}
.block-container{max-width:1440px;padding:0 72px 44px}
h1,h2,h3,p,div,span,label,button,input{font-family:var(--font)}
h1{font-size:56px;line-height:60px;font-weight:700;letter-spacing:-.03em;color:var(--t1);margin:0 0 8px}
h2{font-size:34px;line-height:40px;letter-spacing:-.02em;color:var(--t1)}
p{color:var(--t2)}
[data-testid="stToolbar"],#MainMenu,footer,[data-testid="stDecoration"]{display:none!important}
header{background:transparent!important}
.hl-top{height:64px;display:flex;align-items:center;justify-content:space-between;border-bottom:1px solid var(--sep);margin-bottom:8px}
.hl-brand{display:flex;align-items:center;gap:10px;font-size:15px;font-weight:600;color:var(--t1)}
[data-testid="stHorizontalBlock"]:has(.hl-brand){height:64px;align-items:center;border-bottom:1px solid var(--sep);margin-bottom:0}
.hl-dot{width:12px;height:12px;border-radius:50%;background:var(--acc);display:inline-block}
.hl-step{width:min(380px,100%);height:40px;margin:8px auto 20px;background:var(--fill);padding:3px;border-radius:20px;display:flex;gap:3px}
.hl-step span{width:50%;height:34px;padding:8px 5px;border-radius:17px;text-align:center;font-size:14px;font-weight:600;line-height:18px;color:var(--t2)}
.hl-step .active{background:#fff;color:var(--t1);box-shadow:var(--sh-seg)}
.hl-sub{font-size:19px;line-height:26px;color:var(--t2);margin:0 0 22px}
.hl-card,[data-testid="stVerticalBlockBorderWrapper"]{background:var(--surface);border:2px solid transparent;border-radius:var(--r-card);box-shadow:var(--sh1)}
[data-testid="stVerticalBlockBorderWrapper"]{padding:18px 20px;height:204px;min-height:204px}
.hl-field-label{font-size:15px;font-weight:500;color:var(--t2);margin:0 0 8px;white-space:normal!important;overflow:hidden!important;display:-webkit-box!important;-webkit-line-clamp:2!important;-webkit-box-orient:vertical!important;overflow-wrap:break-word!important;line-height:1.25!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-invalid-marker){border-color:var(--high-t);box-shadow:0 0 0 4px var(--err-glow)}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-invalid-marker) [data-testid="stNumberInput"] input{color:var(--high-t)!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-shake-marker){animation:hl-shake 500ms var(--out) both}
@keyframes hl-shake{0%,100%{transform:translateX(0)}25%{transform:translateX(8px)}50%{transform:translateX(-6px)}75%{transform:translateX(4px)}}
.hl-value{height:64px;display:flex;align-items:center;gap:8px;font-size:56px;line-height:64px;font-weight:700;letter-spacing:-.04em;color:var(--t1);font-variant-numeric:tabular-nums;margin-bottom:2px}
[data-testid="stToggle"] [role="switch"]{width:34px!important;height:20px!important;min-width:34px!important}
[data-testid="stToggle"] [role="switch"]:focus-visible{outline:4px solid var(--ring);outline-offset:2px}
[data-testid="stNumberInput"]{height:64px}
[data-testid="stNumberInput"] input{height:64px!important;font-size:56px!important;line-height:64px!important;font-weight:700!important;letter-spacing:-.04em!important;color:var(--t1)!important;border:0!important;background:transparent!important;padding:0!important}
[data-testid="stNumberInput"] button{display:none!important}
[data-testid="stNumberInput"]>div{border:0!important;background:transparent!important;box-shadow:none!important}
.hl-unit{font-size:15px;line-height:20px;color:var(--t2);font-weight:500;letter-spacing:0}
.num,.unit,.val{unicode-bidi:isolate}
[data-testid="stSlider"]{padding-top:2px}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{border:3px solid white;box-shadow:var(--sh-thumb);width:20px;height:20px}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div{height:8px;border-radius:4px}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:focus-visible{outline:4px solid var(--ring);outline-offset:2px}
[data-testid="stNumberInput"] input{border-radius:12px;font-variant-numeric:tabular-nums}
[data-testid="stCheckbox"] label{font-size:12px!important;color:var(--t2)!important}
[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"],div.stButton>button,div.stFormSubmitButton>button{
min-height:56px;border-radius:28px;padding:0 36px;font-size:18px;font-weight:600;
transition:transform 380ms var(--spring),filter 120ms,background 180ms;
}
[data-testid^="stBaseButton"]:active{transform:scale(.95);filter:brightness(.88);transition-duration:120ms}
[data-testid="stBaseButton-primary"]{background:var(--acc);border:1px solid var(--acc);color:#fff}
[data-testid="stBaseButton-primary"]:disabled{background:var(--btn-off-bg);border-color:var(--btn-off-bg);color:var(--btn-off-t)}
[data-testid="stBaseButton-secondary"]{background:var(--acc-t);border:1px solid transparent;color:var(--acc)}
[data-testid="stBaseButton-primary"]:focus-visible,[data-testid="stBaseButton-secondary"]:focus-visible{outline:4px solid var(--ring);outline-offset:2px}
[data-testid="stSegmentedControl"]{background:var(--fill);border-radius:999px;padding:3px}
[data-testid="stHorizontalBlock"]:has(.hl-brand) [data-testid="stSegmentedControl"]{width:132px;height:34px}
.hl-bottom-marker~[data-testid="stHorizontalBlock"] [data-testid="stSegmentedControl"]{width:430px;max-width:100%;height:44px}
[data-testid="stSegmentedControl"] button{border-radius:999px!important;font-weight:600}
[data-testid="stRadio"] [role="radiogroup"]{gap:4px}
.hl-result{background:var(--surface);border-radius:28px;padding:36px;box-shadow:var(--sh1);height:508px;min-height:508px;position:relative;overflow:hidden}
.hl-result.hl-enter{animation:hl-enter 500ms var(--spring) 400ms both}
.hl-result.lvl-low{--c:var(--low);--ct:var(--low-t);--cb:var(--low-bg)}
.hl-result.lvl-mod{--c:var(--mod);--ct:var(--mod-t);--cb:var(--mod-bg)}
.hl-result.lvl-high{--c:var(--high);--ct:var(--high-t);--cb:var(--high-bg)}
.hl-card.lvl-low{--c:var(--low);--ct:var(--low-t);--cb:var(--low-bg)}
.hl-card.lvl-mod{--c:var(--mod);--ct:var(--mod-t);--cb:var(--mod-bg)}
.hl-card.lvl-high{--c:var(--high);--ct:var(--high-t);--cb:var(--high-bg)}
.hl-eyebrow{font-size:15px;font-weight:500;color:var(--t2);margin-bottom:12px}
.hl-prob{font-size:clamp(96px,10.4vw,150px);line-height:1;font-weight:700;letter-spacing:-.05em;color:var(--ct);font-variant-numeric:tabular-nums;direction:ltr;unicode-bidi:isolate}
.hl-pill{display:inline-block;background:var(--cb);color:var(--ct);padding:8px 18px;border-radius:20px;font-size:17px;font-weight:700;margin-top:10px;opacity:1}
.hl-result.hl-enter .hl-pill{opacity:0;animation:hl-pill 500ms var(--spring) 2300ms forwards}
@keyframes hl-pill{from{opacity:0;transform:scale(.75)}to{opacity:1;transform:scale(1)}}
.hl-sentence{font-size:16px;line-height:1.55;color:var(--t2);margin-top:16px}
.hl-meter{position:absolute;inset-inline:36px;bottom:36px;padding-top:10px}
.hl-track{height:12px;display:flex;gap:3px;border-radius:6px;overflow:hidden;direction:ltr}
.hl-zone{height:12px;opacity:.35}
.hl-zone.low{flex:30 1 0;background:var(--low)}
.hl-zone.mod{flex:30 1 0;background:var(--mod)}
.hl-zone.high{flex:40 1 0;background:var(--high)}
.hl-zone.on{opacity:1}
.hl-result.hl-enter .hl-zone.on{animation:hl-zone 500ms var(--spring) 2300ms both}
@keyframes hl-zone{from{opacity:.35}to{opacity:1}}
.hl-knob{position:absolute;top:1px;left:var(--p);transform:translateX(-50%);width:28px;height:28px;border:4px solid white;border-radius:50%;background:#fff;border:4px solid var(--ct);box-shadow:var(--sh-knob)}
.hl-result.hl-enter .hl-knob{left:0;animation:hl-knob 1500ms var(--spring) 750ms forwards}
@keyframes hl-knob{to{left:var(--p)}}
.hl-zone-labels{display:flex;direction:ltr;margin-top:16px;font-size:13px;font-weight:600;color:var(--t3)}
.hl-zone-labels span{text-align:center}
.hl-zone-labels span{flex:1}
.hl-zone-labels .on{color:var(--ct)}
.hl-caption{font-size:12px;color:var(--t3);margin-top:10px}
.hl-rec-title{font-size:19px;line-height:24px;font-weight:600;color:var(--t1);margin:0 0 8px}
.hl-rec-title span{display:inline-block;width:10px;height:10px;border-radius:50%;background:var(--acc);font-size:0;vertical-align:middle;transform:translateY(7px)}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-rec-title){height:150px;min-height:150px;padding:24px 26px}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-inputs){height:176px;min-height:176px;padding:20px 26px}
.hl-rec-body{font-size:15px;line-height:22px;color:var(--t2);margin:0}
.hl-inputs{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.hl-chip{background:var(--fill);border-radius:12px;padding:6px 12px;font-size:13px;color:var(--t2)}
.hl-chip b{color:var(--t1);direction:ltr;unicode-bidi:isolate}
.hl-disclaimer{background:var(--cb,var(--neu-bg));border-radius:18px;padding:18px 24px;color:var(--t1);font-size:15px;line-height:22px;margin-top:24px}
.hl-disclaimer b{color:var(--ct,var(--neu-t))}
.hl-disclaimer.lvl-low{--ct:var(--low-t);--cb:var(--low-bg)}
.hl-disclaimer.lvl-mod{--ct:var(--mod-t);--cb:var(--mod-bg)}
.hl-disclaimer.lvl-high{--ct:var(--high-t);--cb:var(--high-bg)}
.hl-footer{font-size:12px;color:var(--t3);text-align:center;margin-top:20px}
.hl-skeleton{background:linear-gradient(90deg,#EEEEF1 0%,#F7F7FA 50%,#EEEEF1 100%);background-size:300% 100%;border-radius:12px;animation:hl-shimmer 3.33s linear infinite}
@keyframes hl-shimmer{from{background-position:300% 0}to{background-position:0 0}}
.hl-spinner{width:56px;height:56px;border:5px solid var(--fill);border-top-color:var(--acc);border-radius:50%;animation:hl-spin .9s linear infinite;margin:22px auto}
@keyframes hl-spin{to{transform:rotate(360deg)}}
.hl-enter{animation:hl-enter 500ms var(--spring) both}
@keyframes hl-enter{from{opacity:0;transform:translateY(26px) scale(.97)}to{opacity:1;transform:translateY(0) scale(1)}}
.hl-error{max-width:640px;min-height:420px;margin:64px auto 0;padding:48px;border-radius:24px;background:var(--surface);box-shadow:var(--sh1);text-align:center}
.hl-error-icon{width:72px;height:72px;border-radius:50%;background:var(--neu-bg);color:var(--neu-t);font-size:40px;font-weight:700;display:grid;place-items:center;margin:0 auto 20px}
.hl-rec-row{height:84px;display:flex;align-items:center;gap:12px;background:var(--surface);border-radius:24px;padding:0 28px;box-shadow:var(--sh1);margin-bottom:12px}
.hl-rec-row.lvl-low{--ct:var(--low-t);--cb:var(--low-bg)}.hl-rec-row.lvl-mod{--ct:var(--mod-t);--cb:var(--mod-bg)}.hl-rec-row.lvl-high{--ct:var(--high-t);--cb:var(--high-bg)}
.hl-rec-num{width:40px;height:40px;flex:0 0 40px;border-radius:50%;background:var(--acc-t);color:var(--acc);display:grid;place-items:center;font-size:18px;font-weight:700}
.hl-rec-tag{margin-inline-start:auto;padding:6px 12px;border-radius:999px;background:var(--fill);color:var(--t2);font-size:13px;font-weight:600;white-space:nowrap}.hl-rec-tag.first{background:var(--cb);color:var(--ct)}
.hl-bottom{position:sticky;bottom:0;z-index:10;background:rgba(245,245,247,.94);backdrop-filter:blur(18px);padding:10px 0;border-top:1px solid var(--sep)}
.hl-status{font-size:14px;color:var(--t2);font-weight:500}.hl-status.ready{color:var(--low-t)}
.hl-progress{height:4px;background:var(--fill);border-radius:9px;overflow:hidden;margin-top:8px}
.hl-progress>span{display:block;height:4px;background:var(--acc)}
.hl-progress.ready>span{background:var(--low)}
.hl-bottom-marker,.hl-rtl-marker,.hl-stepper-marker{display:none}
.element-container:has(.hl-rtl-marker),.element-container:has(.hl-stepper-marker){height:0!important;margin:0!important;padding:0!important}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker){position:relative;max-width:380px;margin:8px auto 20px;background:var(--fill);padding:3px;border-radius:20px}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker)::before{content:"";position:absolute;top:3px;left:3px;width:calc(50% - 4.5px);height:34px;background:#fff;border-radius:17px;box-shadow:var(--sh-seg);transition:transform 500ms var(--spring) 50ms}
[data-testid="stVerticalBlock"]:has(.hl-stepper-marker.results)::before{transform:translateX(100%)}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton-primary"],
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton-secondary"]{position:relative;z-index:1;background:transparent!important;border:0!important;box-shadow:none!important;color:var(--t2);min-height:34px;height:34px;border-radius:17px;padding:0 6px;font-size:14px}
[data-testid="stVerticalBlock"]:has(.hl-stepper-marker.input) [data-testid="stBaseButton-primary"]:first-of-type,
[data-testid="stVerticalBlock"]:has(.hl-stepper-marker.results) [data-testid="stBaseButton-primary"]{color:var(--t1)}
[dir="rtl"] [data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker)::before{left:auto;right:3px}
[dir="rtl"] [data-testid="stVerticalBlock"]:has(.hl-stepper-marker.results)::before{transform:translateX(-100%)}
.hl-screen-enter{animation:hl-slide-in 450ms var(--inout) both}
@keyframes hl-slide-in{from{opacity:0;transform:translateX(60px)}to{opacity:1;transform:translateX(0)}}
[dir="rtl"] .hl-screen-enter{animation-name:hl-slide-in-rtl}
@keyframes hl-slide-in-rtl{from{opacity:0;transform:translateX(-60px)}to{opacity:1;transform:translateX(0)}}
.hl-fill{display:block;height:1px;animation:hl-fill-in 500ms var(--spring) calc(420ms + var(--i,0)*55ms) both}
@keyframes hl-fill-in{from{opacity:0;transform:scale(.85)}to{opacity:1;transform:scale(1)}}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill) [data-testid="stNumberInput"],
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill) [data-testid="stSlider"] [role="slider"]{animation:hl-fill-in 500ms var(--spring) 420ms both}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:1"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:1"]) [data-testid="stSlider"] [role="slider"]{animation-delay:475ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:2"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:2"]) [data-testid="stSlider"] [role="slider"]{animation-delay:530ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:3"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:3"]) [data-testid="stSlider"] [role="slider"]{animation-delay:585ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:4"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:4"]) [data-testid="stSlider"] [role="slider"]{animation-delay:640ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:5"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:5"]) [data-testid="stSlider"] [role="slider"]{animation-delay:695ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:6"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:6"]) [data-testid="stSlider"] [role="slider"]{animation-delay:750ms}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:7"]) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill[style*="--i:7"]) [data-testid="stSlider"] [role="slider"]{animation-delay:805ms}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div{transition:width 500ms var(--spring)}
[data-testid="stSlider"]:has([aria-disabled="true"]){opacity:.4}
[data-testid="stToggle"] button:focus-visible,[data-testid="stCheckbox"] input:focus-visible{outline:4px solid var(--ring);outline-offset:2px}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker){max-width:380px;margin:8px auto 34px;background:var(--fill);padding:3px;border-radius:20px}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton-primary"]{background:#fff;border:0;color:var(--t1);box-shadow:var(--sh-seg)}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton-secondary"]{background:transparent;border:0;color:var(--t2)}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton"]{min-height:34px;height:34px;border-radius:17px;padding:0 6px;font-size:14px}
[dir="rtl"] [data-testid="stSlider"]{direction:rtl}
[data-testid="stVerticalBlock"]:has(>.element-container .hl-bottom-marker){position:sticky;bottom:0;z-index:10;background:rgba(245,245,247,.94);backdrop-filter:blur(18px);padding:10px 0;border-top:1px solid var(--sep)}
.status-label{font-size:14px;font-weight:600;color:var(--t2)}
.st-key-next_steps_button [data-testid="stBaseButton-secondary"]{min-height:44px;height:44px}
@property --ip{syntax:"<integer>";inherits:false;initial-value:0}
@property --dp{syntax:"<integer>";inherits:false;initial-value:0}
.hl-count{counter-reset:ip var(--ip) dp var(--dp);position:relative;direction:ltr;unicode-bidi:isolate}
.hl-count::after{content:counter(ip) "." counter(dp) "%"}
.hl-count .hl-final{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);white-space:nowrap;border:0}
@keyframes hl-count-int{to{--ip:var(--target-int)}}
@keyframes hl-count-dec{0%,50%{--dp:0}to{--dp:var(--target-dec)}}
.hl-count{animation:hl-count-int 2s var(--count) 650ms forwards,hl-count-dec 800ms var(--count) 1850ms forwards}
.stApp:has(.hl-rtl-marker.rtl){direction:rtl;font-family:var(--font-ar)}
.stApp:has(.hl-rtl-marker.rtl) [data-testid="stHorizontalBlock"]{direction:rtl}
.stApp:has(.hl-rtl-marker.rtl) *{letter-spacing:0!important}
.stApp:has(.hl-rtl-marker.rtl) h1,.stApp:has(.hl-rtl-marker.rtl) h2,.stApp:has(.hl-rtl-marker.rtl) h3,.stApp:has(.hl-rtl-marker.rtl) p,.stApp:has(.hl-rtl-marker.rtl) div,.stApp:has(.hl-rtl-marker.rtl) span,.stApp:has(.hl-rtl-marker.rtl) label,.stApp:has(.hl-rtl-marker.rtl) button,.stApp:has(.hl-rtl-marker.rtl) input{font-family:var(--font-ar)!important}
.stApp:has(.hl-rtl-marker.rtl) .hl-screen-enter{animation-name:hl-slide-in-rtl}
.stApp:has(.hl-rtl-marker.rtl) [data-testid="stNumberInput"] input{direction:ltr;unicode-bidi:isolate;text-align:start}
.stApp:has(.hl-rtl-marker.rtl) [data-testid="stSlider"]{direction:rtl}
.stApp:has(.hl-rtl-marker.rtl) [data-testid="stVerticalBlock"]:has(.hl-stepper-marker)::before{left:auto;right:3px}
.stApp:has(.hl-rtl-marker.rtl) [data-testid="stVerticalBlock"]:has(.hl-stepper-marker.results)::before{transform:translateX(-100%)}
.stApp:has(.hl-rtl-marker.rtl) .hl-top,.stApp:has(.hl-rtl-marker.rtl) .hl-step{direction:rtl}
.stApp:has(.hl-rtl-marker.rtl) .hl-prob,.stApp:has(.hl-rtl-marker.rtl) .hl-chip b,.stApp:has(.hl-rtl-marker.rtl) .num,.stApp:has(.hl-rtl-marker.rtl) .unit,.stApp:has(.hl-rtl-marker.rtl) .val{direction:ltr;unicode-bidi:isolate}
.stApp:has(.hl-rtl-marker.rtl) .hl-track{flex-direction:row-reverse}
.stApp:has(.hl-rtl-marker.rtl) .hl-zone-labels{flex-direction:row-reverse}
.stApp:has(.hl-rtl-marker.rtl) .hl-knob{left:auto;right:var(--p);transform:translateX(50%)}
.stApp:has(.hl-rtl-marker.rtl) .hl-result.hl-enter .hl-knob{right:0;animation:hl-knob-rtl 1500ms var(--spring) 750ms forwards}
[dir="rtl"] *{letter-spacing:0!important}
[dir="rtl"] [data-testid="stHorizontalBlock"]{direction:rtl}
[dir="rtl"] .hl-top,[dir="rtl"] .hl-step{direction:rtl}
[dir="rtl"] .hl-prob,[dir="rtl"] .hl-chip b,[dir="rtl"] .num,[dir="rtl"] .unit,[dir="rtl"] .val{direction:ltr;unicode-bidi:isolate}
[dir="rtl"] .hl-track{flex-direction:row-reverse}[dir="rtl"] .hl-zone-labels{flex-direction:row-reverse}
[dir="rtl"] .hl-knob{left:auto;right:var(--p);transform:translateX(50%);animation-name:none}
[dir="rtl"] .hl-result.hl-enter .hl-knob{right:0;animation:hl-knob-rtl 1500ms var(--spring) 750ms forwards}
@keyframes hl-knob-rtl{to{right:var(--p)}}
@media(max-width:760px){
.block-container{padding:12px 16px 104px}
h1{font-size:34px;line-height:40px}
.hl-prob{font-size:96px;line-height:96px}
.hl-result{height:auto;min-height:508px;width:100%;padding:26px}
.hl-meter{inset-inline:26px}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;gap:12px}
[data-testid="column"]{min-width:100%!important;flex:1 1 100%!important}
[data-testid="stHorizontalBlock"]:has(.hl-brand){flex-wrap:nowrap;gap:8px}
[data-testid="stHorizontalBlock"]:has(.hl-brand) [data-testid="column"]:first-child{min-width:0!important;flex:1 1 auto!important}
[data-testid="stHorizontalBlock"]:has(.hl-brand) [data-testid="column"]:last-child{min-width:132px!important;flex:0 0 132px!important}
[data-testid="stVerticalBlock"]:has(.hl-stepper-marker) [data-testid="stHorizontalBlock"]{flex-wrap:nowrap;gap:4px}
[data-testid="stVerticalBlock"]:has(.hl-stepper-marker) [data-testid="column"]{min-width:0!important;flex:1 1 0!important}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value),
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has([data-testid="stNumberInput"]){flex-wrap:nowrap;gap:8px}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value) [data-testid="column"]:first-child,
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has([data-testid="stNumberInput"]) [data-testid="column"]:first-child{min-width:0!important;flex:3 1 0!important}
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value) [data-testid="column"]:last-child,
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has([data-testid="stNumberInput"]) [data-testid="column"]:last-child{min-width:0!important;flex:1 1 0!important}
[data-testid="stVerticalBlockBorderWrapper"]{height:auto;min-height:168px}
div.stButton>button,[data-testid="stBaseButton-primary"],[data-testid="stBaseButton-secondary"]{width:100%}
.hl-bottom{position:fixed;inset-inline:0;bottom:0;padding:10px 16px}
.hl-rec-row{padding:0 16px}
}
@media(prefers-reduced-motion:reduce){
*,*::before,*::after{animation-duration:150ms!important;animation-delay:0ms!important;transition-duration:150ms!important}
.hl-enter,.hl-screen-enter,.hl-result.hl-enter{animation-name:hl-fade!important;transform:none!important}
.hl-result.hl-enter .hl-pill,.hl-result.hl-enter .hl-zone.on,.hl-fill,[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill) [data-testid="stNumberInput"],[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-fill) [data-testid="stSlider"] [role="slider"]{animation-name:hl-fade!important}
.hl-result.hl-enter .hl-knob{animation:none!important;left:var(--p)}
.hl-spinner{animation:hl-pulse 1s ease-in-out infinite alternate}
.hl-skeleton{animation:hl-pulse 1s ease-in-out infinite alternate;background-position:0 0}
.hl-count::after{content:attr(data-final)}.hl-count{animation:none}
.hl-prob{animation:none}
.hl-knob{animation:none;left:var(--p)}
[dir="rtl"] .hl-knob,.stApp:has(.hl-rtl-marker.rtl) .hl-knob{left:auto;right:var(--p)}
[data-testid^="stBaseButton"]:active{transform:none!important;filter:none!important}
.hl-invalid-marker{animation:none!important}
}
@keyframes hl-pulse{from{opacity:.45}to{opacity:1}}
@keyframes hl-fade{from{opacity:0}to{opacity:1}}
/* Health Light fidelity refinements */
[data-testid="stVerticalBlockBorderWrapper"]{padding:22px 24px}
.hl-field-label{font-size:15px;line-height:20px;font-weight:500;color:var(--t2)}
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stToggle"]){position:relative;padding-top:24px}
[data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stToggle"]) [data-testid="stToggle"]{position:absolute;inset-block-start:14px;inset-inline-end:20px;z-index:2}
[data-testid="stToggle"] [role="switch"]{width:34px!important;height:20px!important;min-width:34px!important}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-invalid-marker) .hl-invalid-message{display:flex;align-items:center;gap:7px;color:var(--high-t);font-size:12.5px;font-weight:600}
.hl-error-dot{width:14px;height:14px;flex:0 0 14px;border-radius:50%;display:inline-grid;place-items:center;background:var(--high);color:#fff;font-size:10px;line-height:14px}
[data-testid="stVerticalBlockBorderWrapper"]:has(.hl-error){max-width:640px;margin:64px auto 0;padding:32px 48px!important;min-height:420px;background:var(--surface);border-radius:24px;box-shadow:var(--sh1)}
.hl-error{max-width:none;min-height:0;margin:0 auto;padding:16px 0 8px;background:transparent;box-shadow:none}
.stApp:has(.hl-rtl-marker.rtl) .hl-prob{letter-spacing:-.02em!important;line-height:1.1}
.stApp:has(.hl-rtl-marker.rtl) h1{line-height:72px}
.stApp:has(.hl-rtl-marker.rtl) .hl-sub{line-height:30px}
.stApp:has(.hl-rtl-marker.rtl) .hl-rec-body{line-height:24px}
[data-testid="stBaseButton-primary"]:focus-visible,[data-testid="stBaseButton-secondary"]:focus-visible,
[data-testid="stSegmentedControl"] button:focus-visible,[data-testid="stRadio"] [role="radio"]:focus-visible,
[data-testid="stNumberInput"] input:focus-visible{outline:4px solid var(--ring)!important;outline-offset:2px}
.hl-status.ready{color:var(--low-t)}
.hl-progress.ready>span{background:var(--low)}
@media(max-width:760px){
  [data-testid="stVerticalBlockBorderWrapper"]{height:168px!important;min-height:168px!important;padding:18px 20px}
  [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stToggle"]){padding-top:24px}
  [data-testid="stVerticalBlockBorderWrapper"]:has(.hl-error){height:auto!important;min-height:420px!important;padding:24px!important;margin:24px 0}
  .hl-error{min-height:0!important;padding:8px 0}
  .hl-result{min-height:508px;width:100%;box-sizing:border-box}
  .hl-bottom-marker~[data-testid="stHorizontalBlock"]{gap:8px}
}
/* Progressive count-up: keep the exact value visible where animation is unsupported. */
.hl-count{animation:none}
.hl-count::after{content:attr(data-final)}
@supports (animation-timeline:auto){
  .hl-count{animation:hl-count-int 2s var(--count) 650ms forwards,hl-count-dec 800ms var(--count) 1850ms forwards}
  .hl-count::after{content:counter(ip) "." counter(dp) "%"}
}

/* LAPTOP / small laptop: 761px to 1279px */
@media (min-width:761px) and (max-width:1279px){
  [data-testid="stHorizontalBlock"]:has([data-testid="stVerticalBlockBorderWrapper"]){flex-wrap:wrap!important;gap:16px!important}
  [data-testid="stHorizontalBlock"]:has([data-testid="stVerticalBlockBorderWrapper"])>[data-testid="stColumn"]{flex:1 1 calc(50% - 8px)!important;min-width:calc(50% - 8px)!important;width:calc(50% - 8px)!important}
  [data-testid="stVerticalBlockBorderWrapper"]{height:auto!important;min-height:0!important;overflow:visible!important}
  [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value){flex-wrap:nowrap!important;gap:8px!important}
  [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value)>[data-testid="stColumn"]:first-child{flex:1 1 auto!important;min-width:0!important;width:auto!important}
  [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stHorizontalBlock"]:has(.hl-value)>[data-testid="stColumn"]:last-child{flex:0 0 auto!important;min-width:0!important;width:auto!important}
  .hl-unit{white-space:nowrap;word-break:normal;overflow-wrap:normal}
  .hl-value{height:auto;min-height:56px;font-size:48px;line-height:56px;white-space:nowrap}
  .hl-result{height:auto!important;min-height:0!important;padding:32px!important;overflow:visible!important}
  .hl-prob{font-size:clamp(96px,12vw,128px);white-space:nowrap}
  .hl-meter{position:relative!important;inset:auto!important;margin-top:28px}
  [data-testid="stHorizontalBlock"]:has(.hl-result){flex-wrap:wrap!important;gap:20px!important}
  [data-testid="stHorizontalBlock"]:has(.hl-result)>[data-testid="stColumn"]{flex:1 1 100%!important;min-width:100%!important;width:100%!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand){flex-wrap:nowrap!important}
  .hl-chip{max-width:100%;overflow-wrap:anywhere}
}
@media (min-width:1440px){[data-testid="stMainBlockContainer"]{max-width:1296px!important;margin-inline:auto}}
/* A. all widths: white box + duplicate slider value */
[data-testid="stNumberInputContainer"],[data-testid="stNumberInput"] [data-baseweb="input"],[data-testid="stNumberInput"] [data-baseweb="base-input"]{background:transparent!important;border:0!important;box-shadow:none!important}
[data-testid="stSliderThumbValue"]{display:none!important}
[data-testid="stSlider"] [data-testid="stTickBarMin"],[data-testid="stSlider"] [data-testid="stTickBarMax"]{font-size:11px}

@media (max-width:760px){
  /* B. header + stepper rows */
  [data-testid="stHorizontalBlock"]{flex-wrap:wrap!important;gap:12px!important}
  [data-testid="stColumn"]{flex:1 1 100%!important;min-width:0!important;width:100%!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand){flex-wrap:nowrap!important;gap:8px!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:first-child{flex:1 1 auto!important;width:auto!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:last-child{flex:0 0 132px!important;width:132px!important;min-width:132px!important}
  [data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:4px!important}
  [data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stColumn"]{flex:1 1 0!important;min-width:0!important;width:auto!important}
  [data-testid="stVerticalBlock"]:has(>.element-container .hl-stepper-marker) [data-testid="stBaseButton"]{width:100%!important;padding:0 4px!important;font-size:13px!important;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
  /* C. field grid: 2 columns */
  [data-testid="stHorizontalBlock"]:has([data-testid="stVerticalBlockBorderWrapper"]){flex-wrap:wrap!important;gap:12px!important}
  [data-testid="stHorizontalBlock"]:has([data-testid="stVerticalBlockBorderWrapper"])>[data-testid="stColumn"]{flex:1 1 calc(50% - 6px)!important;min-width:calc(50% - 6px)!important;width:calc(50% - 6px)!important}
  [data-testid="stVerticalBlockBorderWrapper"]{height:auto!important;min-height:0!important;overflow:visible!important;padding:14px!important}
  /* D. value fits its card */
  [data-testid="stNumberInput"]{height:auto!important}
  [data-testid="stNumberInput"] input{font-size:30px!important;line-height:40px!important;height:40px!important;letter-spacing:-.03em!important;min-width:0}
  .hl-value{font-size:30px!important;line-height:40px!important;height:40px!important;min-height:0!important}
  .hl-value[style*="font-size:21px"]{font-size:15px!important}
  .hl-field-label{font-size:13px;line-height:18px;overflow-wrap:break-word;word-break:normal;hyphens:auto}
  .hl-unit{font-size:12px;white-space:nowrap}
  /* E. unavailable toggle */
  [data-testid="stToggle"] label,[data-testid="stToggle"] p{font-size:12px!important;line-height:16px!important;white-space:normal!important;overflow-wrap:normal!important;word-break:normal!important}
  [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stToggle"]){padding-top:44px!important}
  [data-testid="stVerticalBlockBorderWrapper"]:has([data-testid="stToggle"]) [data-testid="stToggle"]{inset-block-start:12px!important;inset-inline-start:14px!important;inset-inline-end:auto!important;max-width:calc(100% - 28px)}
}
/* header row */
[data-testid="stHorizontalBlock"]:has(.hl-brand){min-height:64px!important;height:auto!important;align-items:center!important;flex-wrap:nowrap!important;gap:8px!important}

/* 1. language switcher (real testid is stButtonGroup) */
.st-key-language_control [data-testid="stButtonGroup"]{width:auto!important}
.st-key-language_control [data-testid="stWidgetLabel"]{display:none!important}
.st-key-language_control [role="radiogroup"]{position:relative;display:grid!important;grid-template-columns:1fr 1fr;direction:ltr!important;gap:0!important;width:136px!important;height:36px!important;padding:3px!important;box-sizing:border-box;background:var(--fill)!important;border:1px solid var(--sep)!important;border-radius:999px!important;isolation:isolate}
.st-key-language_control [role="radiogroup"]::before{content:"";position:absolute;top:3px;left:3px;width:calc(50% - 3px);height:calc(100% - 6px);background:var(--surface);border-radius:999px;z-index:0;pointer-events:none;box-shadow:0 1px 2px rgba(0,0,0,.10),0 2px 6px rgba(0,0,0,.06);transition:transform 260ms cubic-bezier(.32,.72,0,1)}
.st-key-language_control [role="radiogroup"]:has(button[aria-checked="true"]:last-of-type)::before{transform:translateX(100%)}
.st-key-language_control [role="radiogroup"] button{position:relative;z-index:1;background:transparent!important;border:0!important;box-shadow:none!important;border-radius:999px!important;min-height:28px!important;height:28px!important;padding:0!important;font-size:13px!important;font-weight:600!important;color:var(--t1)!important;opacity:.6;transition:opacity 180ms ease,color 180ms ease}
.st-key-language_control [role="radiogroup"] button[aria-checked="true"]{color:var(--acc)!important;opacity:1}
.st-key-language_control [role="radiogroup"] button:hover{background:transparent!important;opacity:1}
.st-key-language_control [role="radiogroup"] button p{margin:0!important;line-height:1!important}

/* 2. phone <=760 */
@media (max-width:760px){
  [data-testid="stHorizontalBlock"]:has(.hl-brand){min-height:56px!important;flex-wrap:nowrap!important;gap:8px!important;align-items:center!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:first-child{flex:1 1 auto!important;width:auto!important;min-width:0!important;max-width:none!important}
  [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:last-child{flex:0 0 136px!important;width:136px!important;min-width:136px!important;max-width:136px!important}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .hl-field-label){flex-wrap:wrap!important;gap:12px!important}
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .hl-field-label)>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important;min-width:100%!important;max-width:100%!important}
  [data-testid="stMainBlockContainer"]:has(.hl-field-label) [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stSelectbox"]){flex-wrap:wrap!important;gap:10px!important}
  [data-testid="stMainBlockContainer"]:has(.hl-field-label) [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [data-testid="stSelectbox"])>[data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important;min-width:100%!important}
  [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label) [data-testid="stHorizontalBlock"]{flex-wrap:nowrap!important;gap:10px!important;align-items:center!important}
  [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label) [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]{min-width:0!important;max-width:none!important}
  [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label) [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:first-child{flex:1 1 auto!important;width:auto!important}
  [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label) [data-testid="stHorizontalBlock"]>[data-testid="stColumn"]:last-child{flex:0 0 auto!important;width:auto!important}
  .hl-value{height:52px!important;min-height:52px!important;font-size:34px!important;line-height:52px!important;white-space:nowrap!important;padding:0!important;box-sizing:border-box;background:transparent!important;margin-bottom:0}
  [data-testid="stNumberInput"]{height:52px!important}
  [data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]{height:52px!important;min-height:52px!important;padding:0!important;background:transparent!important;border:0!important;border-radius:0!important;display:flex!important;align-items:center!important}
  [data-testid="stNumberInput"] input[type="number"]{height:auto!important;font-size:34px!important;line-height:1!important;font-weight:700!important;letter-spacing:-.03em!important;color:var(--t1)!important;padding:0!important;background:transparent!important;border:0!important;border-radius:0!important}
  [data-testid="stNumberInput"] button{display:none!important}
  [data-testid="stSliderThumbValue"]{display:none!important}
  [data-testid="stSlider"] [data-testid="stSliderTickBar"]{display:none!important}
  .hl-field-label{font-size:13px!important;white-space:normal!important;overflow-wrap:break-word!important;word-break:normal!important}
  .hl-unit{font-size:15px!important;white-space:nowrap!important}
  [data-testid="stToggle"]{gap:10px!important}
  [data-testid="stToggle"] [data-testid="stWidgetLabel"]{white-space:normal!important}
}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label) [data-testid="stMarkdownContainer"]>div[style*="space-between"]{direction:ltr!important}

/* 3. stepper */
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker){isolation:isolate;padding:3px!important;gap:0!important;border-radius:22px!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker)::before{top:3px!important;bottom:3px!important;height:auto!important;left:3px!important;width:calc(50% - 4.5px)!important;z-index:0!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker) [data-testid^="stBaseButton"]{position:relative!important;z-index:2!important;min-height:40px!important;height:40px!important;padding:0 8px!important;font-size:14px!important;line-height:1.15!important;border-radius:20px!important;white-space:nowrap!important;background:transparent!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker) [data-testid="stBaseButton-primary"]{background:transparent!important;border-color:transparent!important}
[dir="rtl"] [data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker)::before{left:auto!important;right:3px!important}

/* 4. bottom */
.st-key-profile_choice [role="radiogroup"]{flex-wrap:wrap!important;width:100%!important;gap:6px!important}
.st-key-profile_choice [role="radiogroup"] button{flex:1 1 100%!important;width:100%!important;min-width:0!important;justify-content:flex-start!important;min-height:44px!important;height:44px!important;padding:0 14px!important;font-size:14px!important;border-radius:12px!important;text-align:start!important}
.st-key-profile_choice [role="radiogroup"] button p{white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important;margin:0!important}
[data-testid="stElementContainer"]:has(.hl-progress){padding-bottom:12px!important}
.hl-progress{margin-bottom:0!important}
.st-key-analyze_btn button:not(:disabled),.st-key-analyze_btn button:not(:disabled) p,.st-key-analyze_btn button:not(:disabled) div,.st-key-analyze_btn button:not(:disabled) span{color:#fff!important}
.st-key-analyze_btn button:disabled,.st-key-analyze_btn button:disabled p{color:var(--btn-off-t)!important}
.st-key-analyze_btn button p{font-weight:600!important}

/* Arabic RTL fixes */
[data-testid="stMainBlockContainer"] h1,[data-testid="stMainBlockContainer"] h2{text-align:start!important}
[data-testid="stSlider"] input[type="range"]{inset-inline:0!important;width:100%!important;opacity:0!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker) [data-testid="stHorizontalBlock"]{width:100%!important;gap:0!important;padding:0!important;margin:0!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker) [data-testid="stColumn"]{flex:1 1 50%!important;width:50%!important;min-width:50%!important;max-width:50%!important}
@media (max-width:760px){[data-testid="stMainBlockContainer"] h1{font-size:34px!important;line-height:42px!important}}

/* Keep Streamlit header from intercepting mobile language-switch taps */
header,[data-testid="stHeader"],[data-testid="stAppHeader"]{pointer-events:none!important}

/* THEME LAYER - written once, switched by one class.
   Light = the app exactly as it is now (no light overrides below).
   Dark  = the glass variant, on .theme-dark. */

:root{
  --strip-bg:rgba(255,255,255,.96);
  --sheet-bg:var(--surface);
  --sheet-bd:var(--sep);
  --row-bd:var(--sep);
  --cta-bg:linear-gradient(180deg,#3D7BF5,#2F63DA);
  --thumb-bg:#fff; --thumb-bd:#fff; --thumb-halo:rgba(0,0,0,0);
  --card-bg:var(--surface); --chip-bg:#F1F3F7;
}

html:has(.theme-dark){
  --surface:rgba(255,255,255,.055); --sep:rgba(255,255,255,.10);
  --t1:#F3F6FF; --t2:rgba(255,255,255,.74); --t3:rgba(255,255,255,.48);
  --ph:rgba(255,255,255,.30); --fill:rgba(255,255,255,.13); --acc:#5B8CFF;
  --strip-bg:linear-gradient(180deg,rgba(255,255,255,.13),rgba(255,255,255,.07));
  --sheet-bg:linear-gradient(180deg,rgba(255,255,255,.075),rgba(255,255,255,.035));
  --sheet-bd:rgba(255,255,255,.11); --row-bd:rgba(255,255,255,.10);
  --cta-bg:linear-gradient(180deg,#6E9BFF,#3F6DF6);
  --thumb-bg:#fff; --thumb-bd:#5B8CFF; --thumb-halo:rgba(91,140,255,.22);
  --card-bg:rgba(255,255,255,.055); --chip-bg:rgba(255,255,255,.07);
}
html:has(.theme-dark) [data-testid="stAppViewContainer"]{background:radial-gradient(130% 90% at 18% -10%,#1E3163 0%,#101A38 38%,#070B16 72%,#04060C 100%)!important}
html:has(.theme-dark) [data-testid="stApp"],html:has(.theme-dark) [data-testid="stMain"],html:has(.theme-dark) section.main,html:has(.theme-dark) body{background:transparent!important;color:var(--t1)!important}

/* header + stepper */
.hl-brand{color:var(--t1)} .hl-brand .hl-dot{background:var(--acc)}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker) [data-testid="stBaseButton-secondary"]{background:transparent!important;border-color:var(--sep)!important;color:var(--t2)!important}
[data-testid="stVerticalBlock"]:has(> .element-container .hl-stepper-marker)::before{background:var(--strip-bg)!important;border-color:var(--sheet-bd)!important}

/* input sheet */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-sheet-marker){background:var(--sheet-bg)!important;border:1px solid var(--sheet-bd)!important;border-radius:22px!important;padding:4px 18px 10px!important;box-shadow:0 1px 2px rgba(0,0,0,.04)!important;gap:0!important}
html:has(.theme-dark) [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-sheet-marker){backdrop-filter:blur(28px) saturate(140%)!important;box-shadow:0 30px 70px -20px rgba(0,0,0,.75),inset 0 1px 0 rgba(255,255,255,.10)!important}
.hl-sec{display:flex;align-items:baseline;justify-content:space-between;padding:16px 0 9px;border-bottom:1px solid var(--row-bd)}
.hl-sec:first-of-type{padding-top:8px}
.hl-sec span{display:flex;align-items:center;gap:8px;font-size:11px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--t2)}
.hl-sec span i{width:7px;height:7px;border-radius:50%;background:var(--acc)}
.hl-sec em{font-style:normal;font-size:12px;color:var(--ph);font-weight:500;unicode-bidi:isolate}

/* one row per field */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label){display:grid!important;grid-template-columns:minmax(0,1fr) 154px!important;column-gap:12px!important;row-gap:2px!important;align-items:center!important;padding:13px 0 10px!important;border:0!important;border-bottom:1px solid var(--row-bd)!important;border-radius:0!important;background:transparent!important;box-shadow:none!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div{min-width:0!important;width:auto!important;max-width:100%!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has(.hl-field-label){grid-column:1!important;grid-row:2!important;justify-self:start!important;width:100%!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has(.hl-unit){grid-column:2!important;grid-row:2!important;justify-self:end!important;width:100%!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has(.hl-unit) [data-testid="stHorizontalBlock"]{width:100%!important;gap:6px!important;justify-content:flex-end!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has(.hl-value):not(:has([data-testid="stColumn"])){grid-column:2!important;grid-row:2!important;justify-self:end!important;width:100%!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has([data-testid="stSlider"]){grid-column:1/3!important;grid-row:3!important;width:100%!important;margin-top:2px!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has([data-testid="stCheckbox"]),[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:has([data-testid="stToggle"]){grid-column:1/3!important;grid-row:1!important;width:100%!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-field-label)>div:not(:has(.hl-field-label)):not(:has(.hl-unit)):not(:has([data-testid="stSlider"])):not(:has([data-testid="stCheckbox"])):not(:has([data-testid="stToggle"])){grid-column:1/3!important;grid-row:4!important;width:100%!important}
.hl-field-label{font-size:15px!important;font-weight:500!important;color:var(--t1)!important;letter-spacing:0!important;text-transform:none!important;white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important;display:block!important;max-width:100%!important;text-align:start!important}
[data-testid="stNumberInput"]{width:100%!important;height:34px!important}
[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]{height:34px!important;min-height:34px!important;justify-content:flex-end!important;background:transparent!important;border:0!important}
[data-testid="stNumberInput"] input[type="number"]{font-size:26px!important;font-weight:700!important;letter-spacing:-.02em!important;text-align:end!important;color:var(--t1)!important;background:transparent!important;border:0!important;padding:0!important}
[data-testid="stNumberInput"] button{display:none!important}
.hl-value{font-size:26px!important;font-weight:700!important;height:34px!important;line-height:34px!important;text-align:end!important;white-space:nowrap!important;color:var(--t1)}
.hl-unit{font-size:11px!important;color:var(--t3)!important;font-weight:500!important;white-space:nowrap!important;text-align:start!important;unicode-bidi:isolate}
[data-testid="stSlider"]{min-height:24px!important;width:100%!important}
[data-testid="stSlider"] [data-baseweb="slider"]>div>div{height:4px!important;background:var(--fill)!important}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]{width:16px!important;height:16px!important;border-width:2px!important;background:var(--thumb-bg)!important;border-color:var(--thumb-bd)!important;box-shadow:0 0 0 4px var(--thumb-halo)!important}
[data-testid="stSliderThumbValue"],[data-testid="stSliderTickBar"]{display:none!important}

/* sticky readiness strip */
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker){position:fixed!important;left:50%!important;bottom:12px!important;transform:translateX(-50%)!important;width:min(900px,calc(100vw - 32px))!important;z-index:60!important;display:grid!important;grid-template-columns:minmax(0,1fr) auto!important;gap:12px!important;align-items:center!important;padding:12px 14px!important;margin:0!important;background:var(--strip-bg)!important;backdrop-filter:blur(20px)!important;border:1px solid var(--sheet-bd)!important;border-radius:22px!important;box-shadow:0 10px 30px rgba(0,0,0,.10)!important}
html:has(.theme-dark) [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker){border-color:rgba(255,255,255,.16)!important;box-shadow:0 20px 50px -12px rgba(0,0,0,.8),inset 0 1px 0 rgba(255,255,255,.18)!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker)>[data-testid="stElementContainer"]:last-child{justify-self:end!important}
.rs{display:flex;align-items:center;gap:12px;min-width:0}
.rs-ring{width:42px;height:42px;border-radius:50%;background:conic-gradient(var(--acc) var(--p,100%),var(--fill) 0);display:grid;place-items:center;flex:0 0 42px}
html:has(.theme-dark) .rs-ring{background:conic-gradient(#7FA3FF var(--p,100%),rgba(255,255,255,.13) 0)!important;box-shadow:0 0 22px rgba(110,150,255,.45)}
.rs-ring b{width:34px;height:34px;border-radius:50%;background:var(--surface);display:grid;place-items:center;font-size:12px;color:var(--t1)}
html:has(.theme-dark) .rs-ring b{background:#0C1326!important;color:#fff!important}
.rs-t{display:flex;flex-direction:column;line-height:1.25;min-width:0;text-align:start}
.rs-t b{font-size:13px;color:var(--t1)} .rs-t span{font-size:11px;color:var(--t3)}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker) [data-testid="stBaseButton-primary"]{background:var(--cta-bg)!important;height:42px!important;min-height:42px!important;border-radius:21px!important;padding:0 18px!important;font-size:14px!important;font-weight:600!important;box-shadow:0 8px 24px -6px rgba(40,90,230,.55)!important}
/* Mobile bottom spacing is set by the responsive readiness-strip rules below. */

/* the two header switches + profile picker */
html:has(.theme-dark) .st-key-theme_control button,html:has(.theme-dark) .st-key-language_control button{background:rgba(255,255,255,.06)!important;border-color:rgba(255,255,255,.14)!important;color:rgba(255,255,255,.72)!important}
html:has(.theme-dark) .st-key-theme_control button[aria-checked="true"],html:has(.theme-dark) .st-key-language_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important;border-color:#fff!important}
html:has(.theme-dark) [data-testid="stBaseButton-secondary"]{background:rgba(255,255,255,.07)!important;border-color:rgba(255,255,255,.14)!important;color:#EAF0FF!important}
html:has(.theme-dark) [data-testid="stBaseButton-secondary"]:hover{background:rgba(255,255,255,.12)!important}
html:has(.theme-dark) [data-testid="stBaseButton-primary"]:disabled{background:rgba(255,255,255,.10)!important;color:rgba(255,255,255,.38)!important;box-shadow:none!important}
.status-label{color:var(--t3)}

/* results page */
.hl-eyebrow{color:var(--t3)}
.hl-prob,.hl-count,.hl-final{color:var(--t1)}
.hl-sentence,.hl-caption{color:var(--t2)}
.hl-track{background:var(--fill)}
.hl-knob{background:var(--thumb-bg);border-color:var(--thumb-bd);box-shadow:0 0 0 4px var(--thumb-halo)}
.hl-rec-title{color:var(--t1)} .hl-rec-body{color:var(--t2)}
.hl-chip{background:var(--chip-bg);color:var(--t2)}
.hl-disclaimer,.hl-footer{color:var(--t3)}
html:has(.theme-dark) .hl-pill{background:rgba(91,140,255,.18)!important;color:#C6D8FF!important;border-color:rgba(120,160,255,.38)!important}
html:has(.theme-dark) .hl-result{background:var(--card-bg)!important;border-color:var(--sheet-bd)!important}
html:has(.theme-dark) [data-testid="stExpander"]{background:rgba(255,255,255,.05)!important;border-color:rgba(255,255,255,.12)!important}
html:has(.theme-dark) [data-testid="stExpander"] summary,html:has(.theme-dark) [data-testid="stExpander"] p,html:has(.theme-dark) [data-testid="stExpander"] span{color:rgba(255,255,255,.80)!important}
html:has(.theme-dark) [data-testid="stExpander"] svg{fill:rgba(255,255,255,.7)!important}
html:has(.theme-dark) [data-testid="stMainBlockContainer"] h1,html:has(.theme-dark) [data-testid="stMainBlockContainer"] h2,html:has(.theme-dark) [data-testid="stMainBlockContainer"] h3,html:has(.theme-dark) [data-testid="stMainBlockContainer"] h4{color:#F3F6FF!important}
html:has(.theme-dark) [data-testid="stMarkdownContainer"] p,html:has(.theme-dark) [data-testid="stMarkdownContainer"] li,html:has(.theme-dark) [data-testid="stMarkdownContainer"] strong{color:rgba(255,255,255,.80)!important}
html:has(.theme-dark) [data-testid="stCaptionContainer"],html:has(.theme-dark) [data-testid="stCaptionContainer"] p{color:rgba(255,255,255,.40)!important}
html:has(.theme-dark) [data-testid="stDataFrame"],html:has(.theme-dark) [data-testid="stTable"]{background:rgba(255,255,255,.04)!important;border:1px solid rgba(255,255,255,.10)!important;border-radius:14px!important}
html:has(.theme-dark) [data-testid="stAlert"]{background:rgba(255,120,120,.12)!important;border:1px solid rgba(255,120,120,.32)!important;color:#FFDCDC!important}
html:has(.theme-dark) [data-testid="stAlert"] p{color:#FFDCDC!important}
html:has(.theme-dark) .hl-invalid-message{color:#FF9A9A!important}
html:has(.theme-dark) [data-testid="stSpinner"] *{color:rgba(255,255,255,.7)!important}
html:has(.theme-dark) hr{border-color:rgba(255,255,255,.10)!important}
html:has(.theme-dark) [data-testid="stVerticalBlockBorderWrapper"]{background:var(--card-bg)!important;border-color:var(--sheet-bd)!important}
html:has(.theme-dark) .hl-disclaimer{background:rgba(255,120,120,.10)!important;color:#FFDCDC!important;border:1px solid rgba(255,120,120,.26)!important;border-radius:16px!important}
html:has(.theme-dark) .hl-footer{background:transparent!important;color:rgba(255,255,255,.40)!important}


@media (min-width:1000px){
 .hl-result{height:auto!important;min-height:0!important;overflow:visible!important;padding-bottom:24px!important}
 .hl-prob{font-size:clamp(64px,7.4vw,104px)!important;line-height:1.02!important;white-space:nowrap!important;height:auto!important;overflow:visible!important}
 .hl-count{font-size:inherit!important;line-height:inherit!important;white-space:nowrap!important}
 .hl-meter{position:static!important;margin-top:18px!important;height:auto!important}
 .hl-zone-labels{margin-top:10px!important}
 .hl-sentence{margin-top:16px!important}
}


@media (max-width:560px){
 html body [data-testid="stHorizontalBlock"]:has(.hl-brand){display:grid!important;grid-template-columns:1fr auto!important;grid-template-rows:auto auto!important;align-items:center!important;row-gap:6px!important;column-gap:10px!important}
 html body [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:has(.hl-brand){grid-column:1!important;grid-row:1/span 2!important;width:auto!important;min-width:0!important;align-self:center!important}
 html body [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:nth-of-type(2){grid-column:2!important;grid-row:1!important;width:auto!important;min-width:0!important}
 html body [data-testid="stHorizontalBlock"]:has(.hl-brand)>[data-testid="stColumn"]:nth-of-type(3){grid-column:2!important;grid-row:2!important;width:auto!important;min-width:0!important}
 .hl-brand{white-space:nowrap!important;font-size:15px!important;line-height:1.25!important}
 .st-key-language_control,.st-key-theme_control{width:132px!important}
 .st-key-language_control [data-testid="stButtonGroup"],.st-key-theme_control [data-testid="stButtonGroup"]{width:100%!important}
 html body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker){display:flex!important;flex-direction:column!important;align-items:stretch!important;gap:10px!important;padding:10px 12px!important;bottom:10px!important;background:var(--strip-bg)!important}
 html body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker) [data-testid="stBaseButton-primary"]{width:100%!important}
 .rs-t{flex-direction:row!important;align-items:baseline!important;gap:8px!important;flex-wrap:nowrap!important}
 .rs-t b,.rs-t span{white-space:nowrap!important;overflow:hidden!important;text-overflow:ellipsis!important}
 [data-testid="stMainBlockContainer"]{padding-bottom:170px!important}
}
.st-key-theme_control button[aria-checked="true"],.st-key-language_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important}
.st-key-theme_control button[aria-checked="true"] *,.st-key-language_control button[aria-checked="true"] *{color:#0B1020!important;fill:#0B1020!important;-webkit-text-fill-color:#0B1020!important}
html:has(.theme-dark) .st-key-profile_choice [data-testid="stButtonGroup"],html:has(.theme-dark) .st-key-profile_choice [data-testid="stVerticalBlock"]{background:transparent!important;border-color:rgba(255,255,255,.14)!important}
html:has(.theme-dark) .st-key-profile_choice button{background:rgba(255,255,255,.07)!important;color:#EAF0FF!important;border:1px solid rgba(255,255,255,.14)!important}
html:has(.theme-dark) .st-key-profile_choice button[aria-checked="true"]{background:rgba(91,140,255,.26)!important;color:#fff!important;border-color:rgba(120,160,255,.55)!important}
html:has(.theme-dark) .status-label{color:rgba(255,255,255,.5)!important}
@media (max-width:560px){
 html body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker) .st-key-analyze_btn{width:100%!important}
 html body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker) .st-key-analyze_btn button{width:100%!important;height:44px!important}
}
html:has(.theme-dark) body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker){background:rgba(10,16,32,.94)!important}

.hl-acc-title{display:flex;align-items:center;min-height:40px;font-size:14px;font-weight:600;color:var(--t2)}
.hl-fold{display:none}
.st-key-profile_toggle,.st-key-strip_toggle{display:flex;justify-content:flex-end}
.st-key-profile_toggle button,.st-key-strip_toggle button{width:40px!important;height:40px!important;min-height:40px!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;color:var(--t3)!important;font-size:15px!important;line-height:1!important;border-radius:12px!important;transition:background .18s ease,color .18s ease!important}
.st-key-profile_toggle button:hover,.st-key-strip_toggle button:hover{background:var(--fill)!important;color:var(--t1)!important}
.st-key-profile_toggle button:focus-visible,.st-key-strip_toggle button:focus-visible{outline:4px solid var(--ring);outline-offset:2px}
[data-testid="stVerticalBlock"]>[data-testid="stElementContainer"]:has(.hl-fold.profile:not(.open))~.st-key-profile_choice{display:none!important}
[data-testid="stVerticalBlock"]>[data-testid="stElementContainer"]:has(.hl-fold.strip:not(.open))~[data-testid="stElementContainer"]:has(.hl-progress),
[data-testid="stVerticalBlock"]>[data-testid="stElementContainer"]:has(.hl-fold.strip:not(.open))~.st-key-analyze_btn{display:none!important}

html body .st-key-language_control [data-testid="stButtonGroup"] button,
html body .st-key-theme_control [data-testid="stButtonGroup"] button{
  flex:1 1 0!important;min-width:0!important;height:28px!important;min-height:28px!important;
  padding:0 6px!important;font-size:13px!important;line-height:1!important;border:0!important;
  border-radius:999px!important;
  transition:background .18s ease,color .18s ease,opacity .18s ease!important;
}
html body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{
  height:30px!important;padding:1px!important;gap:0!important;border-radius:999px!important;
}
html body .st-key-language_control,html body .st-key-theme_control{width:132px!important;min-width:132px!important;max-width:132px!important}
html body .st-key-language_control [data-testid="stButtonGroup"],html body .st-key-theme_control [data-testid="stButtonGroup"]{width:132px!important}
html body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{
  background:rgba(0,0,0,.05)!important;border:0!important;
}
html body .st-key-language_control button[aria-checked="false"],
html body .st-key-theme_control button[aria-checked="false"]{background:transparent!important}
html:has(.theme-dark) body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html:has(.theme-dark) body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{background:rgba(255,255,255,.08)!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="false"],
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="false"]{background:transparent!important;color:rgba(255,255,255,.72)!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="true"],
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="true"] *,
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="true"] *{color:#0B1020!important;-webkit-text-fill-color:#0B1020!important}
html body .st-key-language_control button[aria-checked="true"],
html body .st-key-theme_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important}
html body .st-key-language_control button[aria-checked="true"] *,
html body .st-key-theme_control button[aria-checked="true"] *{color:#0B1020!important;-webkit-text-fill-color:#0B1020!important}
html:has(.theme-dark) body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"].st-key-profile_choice){background:transparent!important;border-color:transparent!important}
html:has(.theme-dark) body .st-key-profile_choice,html:has(.theme-dark) body .st-key-profile_choice>*{background:transparent!important}

.hl-acc-title{display:flex;align-items:center;min-height:40px;font-size:14px;font-weight:600;color:var(--t2)}
.hl-fold{display:none}
.st-key-profile_toggle button,.st-key-strip_toggle button{width:40px!important;height:40px!important;min-height:40px!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;color:var(--t3)!important;font-size:15px!important;line-height:1!important;border-radius:12px!important;transition:background .18s ease,color .18s ease!important}
.st-key-profile_toggle button:hover,.st-key-strip_toggle button:hover{background:var(--fill)!important;color:var(--t1)!important}
.st-key-profile_head{display:grid!important;grid-template-columns:minmax(0,1fr) 40px!important;align-items:center!important;column-gap:6px!important}
.st-key-bar_row{display:grid!important;grid-template-columns:minmax(0,1fr) auto 40px!important;align-items:center!important;column-gap:8px!important}
.st-key-bar_row>*:has(.hl-progress){grid-column:1!important}
.st-key-bar_row>.st-key-analyze_btn{grid-column:2!important}
.st-key-bar_row>.st-key-strip_toggle{grid-column:3!important}
.st-key-bar_row .st-key-analyze_btn button{width:auto!important;min-width:0!important;height:40px!important;min-height:40px!important;padding:0 16px!important;font-size:13px!important;white-space:nowrap!important;border-radius:999px!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-fold.profile:not(.open)) .st-key-profile_choice{display:none!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-fold.strip:not(.open)) .st-key-analyze_btn,
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-fold.strip:not(.open)) .hl-progress{display:none!important}

html body .st-key-language_control [data-testid="stButtonGroup"] button,
html body .st-key-theme_control [data-testid="stButtonGroup"] button{
  flex:1 1 0!important;min-width:0!important;height:28px!important;min-height:28px!important;
  padding:0 6px!important;font-size:13px!important;line-height:1!important;border:0!important;
  border-radius:999px!important;
  transition:background .18s ease,color .18s ease,opacity .18s ease!important;
}
html body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{
  height:30px!important;padding:1px!important;gap:0!important;border-radius:999px!important;
}
html body .st-key-language_control,html body .st-key-theme_control{width:132px!important;min-width:132px!important;max-width:132px!important}
html body .st-key-language_control [data-testid="stButtonGroup"],html body .st-key-theme_control [data-testid="stButtonGroup"]{width:132px!important}
html body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{
  background:rgba(0,0,0,.05)!important;border:0!important;
}
html body .st-key-language_control button[aria-checked="false"],
html body .st-key-theme_control button[aria-checked="false"]{background:transparent!important}
html:has(.theme-dark) body .st-key-language_control [data-testid="stButtonGroup"]>div[role="radiogroup"],
html:has(.theme-dark) body .st-key-theme_control [data-testid="stButtonGroup"]>div[role="radiogroup"]{background:rgba(255,255,255,.08)!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="false"],
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="false"]{background:transparent!important;color:rgba(255,255,255,.72)!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="true"],
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important}
html:has(.theme-dark) body .st-key-language_control button[aria-checked="true"] *,
html:has(.theme-dark) body .st-key-theme_control button[aria-checked="true"] *{color:#0B1020!important;-webkit-text-fill-color:#0B1020!important}
html body .st-key-language_control button[aria-checked="true"],
html body .st-key-theme_control button[aria-checked="true"]{background:#fff!important;color:#0B1020!important}
html body .st-key-language_control button[aria-checked="true"] *,
html body .st-key-theme_control button[aria-checked="true"] *{color:#0B1020!important;-webkit-text-fill-color:#0B1020!important}
html:has(.theme-dark) body [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"].st-key-profile_choice){background:transparent!important;border-color:transparent!important}
html:has(.theme-dark) body .st-key-profile_choice,html:has(.theme-dark) body .st-key-profile_choice>*{background:transparent!important}

.hl-acc-title{display:flex;align-items:center;min-height:40px;font-size:14px;font-weight:600;color:var(--t2)}
.hl-fold{display:none}
.st-key-profile_toggle button,.st-key-strip_toggle button{width:40px!important;height:40px!important;min-height:40px!important;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;color:var(--t3)!important;font-size:15px!important;line-height:1!important;border-radius:12px!important;transition:background .18s ease,color .18s ease!important}
.st-key-profile_toggle button:hover,.st-key-strip_toggle button:hover{background:var(--fill)!important;color:var(--t1)!important}
.st-key-profile_head{display:grid!important;grid-template-columns:minmax(0,1fr) 40px!important;align-items:center!important;column-gap:6px!important}
.hl-bar-head{display:flex;align-items:center;gap:8px;min-height:40px;flex-wrap:wrap}
.hl-ring{width:34px;height:34px;flex:0 0 34px;border-radius:50%;display:grid;place-items:center;background:rgba(0,0,0,.06);color:var(--t1);font-size:13px;font-weight:700;line-height:1}
html:has(.theme-dark) .hl-ring{background:rgba(255,255,255,.12);color:#fff}
.hl-hint{font-size:11px;color:var(--t3);line-height:1.2}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-bottom-marker),
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rs-marker){background:transparent!important;border-top:0!important;padding:0!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-bar-card){background:var(--surface)!important;border:1px solid var(--sep)!important;border-radius:20px!important;padding:12px!important}
html:has(.theme-dark) [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-bar-card){background:rgba(10,16,32,.96)!important;border-color:rgba(255,255,255,.12)!important}
.st-key-bar_row{display:grid!important;grid-template-columns:minmax(0,1fr) 40px!important;grid-template-areas:"head chev" "act act"!important;align-items:center!important;column-gap:6px!important;row-gap:8px!important}
.st-key-bar_row>*:has(.hl-bar-head){grid-area:head!important}
.st-key-bar_row>.st-key-strip_toggle{grid-area:chev!important}
.st-key-bar_row>.st-key-analyze_btn{grid-area:act!important}
.st-key-bar_row .st-key-analyze_btn button{width:100%!important;height:44px!important;min-height:44px!important;border-radius:999px!important;font-size:14px!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-fold.profile:not(.open)) .st-key-profile_choice{display:none!important}
[data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .hl-fold.strip:not(.open)) .st-key-analyze_btn{display:none!important}
</style>
"""

st.set_page_config(
    page_title="Diabetes Risk Analysis",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(CSS, unsafe_allow_html=True)

T = {
"en": {
"eyebrow":"EDUCATIONAL HEALTH SCREENING","title":"Diabetes Risk Analysis","subtitle":"A machine-learning demonstration that turns health indicators into an understandable estimate.",
"input":"Health information","results":"Your results","intro":"Enter the available measurements. The model uses the same eight features used during training.",
"age":"Age (years)","preg":"Number of pregnancies","glucose":"2-hour glucose (mg/dL)","bp":"Diastolic blood pressure (mmHg)","skin":"Triceps skinfold (mm)","insulin":"2-hour serum insulin (µU/mL)","bmi":"BMI (kg/m²)","pedigree":"Family-history indicator score","pedigree_help":"A dataset-specific score derived from family-history information; it is not a simple Yes/No answer.",
"unknown":"Measurement unavailable","demo":"Example profile","manual":"Manual entry","low_demo":"Low illustrative example","mid_demo":"Moderate illustrative example","high_demo":"High illustrative example",
"analyze":"Analyze my information","back":"Edit information","estimated":"Model-estimated probability","low":"Low indicator","moderate":"Moderate indicator","high":"High indicator",
"low_sentence":"The model found a lower likelihood of a positive diabetes label in its training dataset.","moderate_sentence":"The model found an intermediate likelihood. Reviewing the result with a healthcare professional may be helpful.","high_sentence":"The model found a higher likelihood. Arrange a medical review and appropriate confirmatory testing.",
"advice":"Recommendations","model":"Model details","selected":"Selected model","metrics":"Held-out test metrics","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1 score","auc":"ROC-AUC",
"disclaimer":"Important limitation","disclaimer_text":"This is an educational model, not a medical device or diagnosis. Its 768 training records are from women aged 21+ of Pima heritage. The percentage is calibrated to this limited dataset and is not a validated personal or future-onset probability for other populations. Confirm health concerns with a qualified healthcare professional. Low / Moderate / High bands are display-only cutoffs, not clinical thresholds.",
"data_note":"The source dataset records 2-hour glucose tolerance measurements, not fasting glucose. Zero values for glucose, blood pressure, skinfold, insulin, and BMI are treated as missing and imputed during training.",
"footer":"No entered health information is saved to a database by this app.","error":"The model could not be loaded. Check that data/diabetes.csv is included and dependencies are installed.","unknown_help":"Leave this measurement unavailable; the model will impute a training-set median.","inputs":"Inputs used for this estimate","not_available":"Not available",
"loading":"Analyzing your information…","not_diagnosis":"Not a diagnosis.","try_again":"Try again","edit_answers":"Edit my answers","error_title":"We couldn't complete the analysis","error_body":"Your information was not saved. Please try again.","ready":"ready","entered":"entered","zone_caption":"Illustrative bands, not clinical cut-offs",
"sec_measure":"Measurements","sec_measure_n":"5 fields","sec_body":"Body & history","sec_body_n":"3 fields","rs_ready":"Ready to analyze","rs_fill":"Fill the rest to analyze","theme_light":"Light","theme_dark":"Dark","step_one":"1 · Health information","step_two":"2 · Your results","next_steps":"What to do next","back_results":"Back to results"
},
"ar": {
"eyebrow":"أداة تعليمية للتوعية الصحية","title":"تحليل مخاطر السكري","subtitle":"نموذج تعليمي للتعلم الآلي يحوّل المؤشرات الصحية إلى تقدير مفهوم.",
"input":"البيانات الصحية","results":"نتيجتك","intro":"أدخل القياسات المتاحة. يستخدم النموذج الخصائص الثمانية نفسها التي دُرّب عليها.",
"age":"العمر (بالسنوات)","preg":"عدد مرات الحمل","glucose":"جلوكوز بعد ساعتين (mg/dL)","bp":"ضغط الدم الانبساطي (mmHg)","skin":"سُمك ثنية الجلد بالعضد (mm)","insulin":"الإنسولين بعد ساعتين (µU/mL)","bmi":"مؤشر كتلة الجسم (kg/m²)","pedigree":"مؤشر التاريخ العائلي","pedigree_help":"قيمة رقمية مرتبطة بالتاريخ العائلي في مجموعة البيانات، وليست إجابة نعم أو لا.",
"unknown":"القياس غير متوفر","demo":"بيانات تجريبية","manual":"إدخال يدوي","low_demo":"مثال توضيحي منخفض","mid_demo":"مثال توضيحي متوسط","high_demo":"مثال توضيحي مرتفع",
"analyze":"حلّل البيانات","back":"تعديل البيانات","estimated":"الاحتمالية المقدّرة بواسطة النموذج","low":"مؤشر منخفض","moderate":"مؤشر متوسط","high":"مؤشر مرتفع",
"low_sentence":"وجد النموذج احتمالية أقل لظهور نتيجة إيجابية للسكري ضمن بيانات التدريب.","moderate_sentence":"وجد النموذج احتمالية متوسطة. قد تكون مراجعة النتيجة مع مختص صحي مفيدة.","high_sentence":"وجد النموذج احتمالية أعلى. يُنصح بمراجعة مختص صحي ومناقشة الفحوصات التأكيدية المناسبة.",
"advice":"نصائح وتوصيات","model":"تفاصيل النموذج","selected":"النموذج المختار","metrics":"مقاييس الاختبار المنفصل","accuracy":"الدقة","precision":"الإحكام","recall":"الاستدعاء","f1":"درجة F1","auc":"المساحة تحت منحنى ROC",
"disclaimer":"حدود مهمة للنموذج","disclaimer_text":"هذا نموذج تعليمي وليس جهازًا طبيًا أو تشخيصًا. تحتوي بيانات التدريب البالغ عددها 768 سجلًا على نساء من أصول بيما بعمر 21 عامًا فأكثر. النسبة مُعايرة لهذه البيانات المحدودة، ولا تمثل احتمالًا شخصيًا أو توقعًا مستقبليًا مثبتًا لباقي الفئات السكانية. ناقش أي مخاوف صحية مع مختص مؤهل. وتصنيفات منخفض/متوسط/مرتفع حدود عرض توضيحية وليست حدودًا طبية.",
"data_note":"تحتوي البيانات الأصلية على قياس الجلوكوز بعد ساعتين من اختبار تحمّل الجلوكوز، وليس سكر الصيام. تُعامل القيم الصفرية للجلوكوز والضغط وسُمك الجلد والإنسولين وBMI كقيم مفقودة ويُعوّض عنها أثناء التدريب.",
"footer":"لا يحفظ التطبيق البيانات الصحية التي تدخلها في قاعدة بيانات.","records":"سجلًا","train":"تدريب","heldout":"اختبار منفصل","comparison":"مقارنة النماذج","error":"تعذر تحميل النموذج. تأكد من وجود data/diabetes.csv وتثبيت المكتبات المطلوبة.","unknown_help":"اترك القياس غير متوفر؛ سيعوّض النموذج عنه بوسيط بيانات التدريب.","inputs":"المدخلات المستخدمة في هذا التقدير","not_available":"غير متوفر",
"loading":"جارٍ تحليل البيانات…","not_diagnosis":"هذا ليس تشخيصًا.","try_again":"إعادة المحاولة","edit_answers":"تعديل إجاباتي","error_title":"تعذّر إكمال التحليل","error_body":"لم يتم حفظ معلوماتك. يُرجى المحاولة مرة أخرى.","ready":"جاهزة","entered":"مدخلة","zone_caption":"نطاقات توضيحية وليست حدودًا طبية",
"sec_measure":"القياسات","sec_measure_n":"5 حقول","sec_body":"الجسم والسجل","sec_body_n":"3 حقول","rs_ready":"جاهز للتحليل","rs_fill":"أكمل الباقي للتحليل","theme_light":"فاتح","theme_dark":"داكن","step_one":"1 · البيانات الصحية","step_two":"2 · النتيجة","next_steps":"نصائح وتوصيات","back_results":"نتيجتك"
}
}

FEATURES_UI = [
    ("Pregnancies","preg",0,20,1,""),
    ("Glucose","glucose",1.0,300.0,1.0,"mg/dL"),
    ("BloodPressure","bp",1.0,150.0,1.0,"mmHg"),
    ("SkinThickness","skin",1.0,100.0,1.0,"mm"),
    ("Insulin","insulin",1.0,900.0,1.0,"µU/mL"),
    ("BMI","bmi",10.0,70.0,0.1,"kg/m²"),
    ("DiabetesPedigreeFunction","pedigree",0.0,3.0,0.01,""),
    ("Age","age",21,100,1,"years"),
]
EXAMPLES = {
    "low": {"Pregnancies":1,"Glucose":92,"BloodPressure":68,"SkinThickness":24,"Insulin":90,"BMI":23.5,"DiabetesPedigreeFunction":.20,"Age":24},
    "moderate": {"Pregnancies":3,"Glucose":125,"BloodPressure":76,"SkinThickness":29,"Insulin":130,"BMI":31.0,"DiabetesPedigreeFunction":.55,"Age":35},
    "high": {"Pregnancies":7,"Glucose":175,"BloodPressure":88,"SkinThickness":38,"Insulin":210,"BMI":39.0,"DiabetesPedigreeFunction":1.10,"Age":48},
    "manual": {"Pregnancies":1,"Glucose":110,"BloodPressure":70,"SkinThickness":25,"Insulin":100,"BMI":27.0,"DiabetesPedigreeFunction":.40,"Age":30},
}
FIELD_LABEL = {
    "en": {k:FEATURE_LABELS[k] for k in FEATURES},
    "ar": {
        "Pregnancies":"عدد مرات الحمل","Glucose":"جلوكوز بعد ساعتين","BloodPressure":"ضغط الدم الانبساطي",
        "SkinThickness":"سُمك ثنية الجلد","Insulin":"الإنسولين بعد ساعتين","BMI":"مؤشر كتلة الجسم",
        "DiabetesPedigreeFunction":"مؤشر التاريخ العائلي","Age":"العمر",
    },
}
PROFILE_LABELS = {
    "en":{"manual":"Manual entry","low":"Low illustrative example","moderate":"Moderate illustrative example","high":"High illustrative example"},
    "ar":{"manual":"إدخال يدوي","low":"مثال توضيحي منخفض","moderate":"مثال توضيحي متوسط","high":"مثال توضيحي مرتفع"},
}

if "language" not in st.session_state: st.session_state.language = "en"
if "language_control" not in st.session_state: st.session_state.language_control = st.session_state.language
if "page" not in st.session_state: st.session_state.page = "input"
if "assessment" not in st.session_state: st.session_state.assessment = None
if "pending_values" not in st.session_state: st.session_state.pending_values = None
if "analysis_error" not in st.session_state: st.session_state.analysis_error = False
if "profile_choice" not in st.session_state: st.session_state.profile_choice = "manual"
if "countup_enabled" not in st.session_state: st.session_state.countup_enabled = False
if "profile_animation" not in st.session_state: st.session_state.profile_animation = False
if "profile_open" not in st.session_state: st.session_state.profile_open = False
if "strip_open" not in st.session_state: st.session_state.strip_open = False
if "loading_started" not in st.session_state: st.session_state.loading_started = 0.0
if "recommendation_view" not in st.session_state: st.session_state.recommendation_view = False
for feature, key, minimum, maximum, step, unit in FEATURES_UI:
    if key not in st.session_state:
        st.session_state[key] = minimum
    if f"num_{key}" not in st.session_state:
        st.session_state[f"num_{key}"] = st.session_state[key]
    if f"touched_{key}" not in st.session_state:
        st.session_state[f"touched_{key}"] = False
for key in ("skin_missing","insulin_missing"):
    if key not in st.session_state: st.session_state[key] = False

def mark_field_touched(key):
    st.session_state[f"touched_{key}"] = True
    st.session_state[f"num_{key}"] = st.session_state[key]

def number_changed(key):
    value = st.session_state[f"num_{key}"]
    st.session_state[f"touched_{key}"] = True
    bounds = next((minimum,maximum) for feature,field_key,minimum,maximum,step,unit in FEATURES_UI if field_key == key)
    if bounds[0] <= value <= bounds[1]:
        st.session_state[key] = value

def apply_profile():
    selected = st.session_state.profile_choice
    if selected == "manual":
        return
    st.session_state.profile_animation = True
    for feature, key, minimum, maximum, step, unit in FEATURES_UI:
        value = EXAMPLES[selected][feature]
        st.session_state[key] = value
        st.session_state[f"num_{key}"] = value
        st.session_state[f"touched_{key}"] = True
    st.session_state.skin_missing = False
    st.session_state.insulin_missing = False

def language_changed():
    st.session_state.language = st.session_state.language_control or st.session_state.language

def theme_changed():
    st.session_state.theme = st.session_state.theme_control

def set_page(page):
    st.session_state.page = page
    st.session_state.recommendation_view = page == "recommendations"

def current_values():
    values = {}
    for feature, key, minimum, maximum, step, unit in FEATURES_UI:
        values[feature] = (
            None if (key == "skin" and st.session_state.skin_missing)
            or (key == "insulin" and st.session_state.insulin_missing)
            else st.session_state[key]
        )
    return values

def find_band_boundary(left_band, right_band):
    low, high = 0.0, 1.0
    for _ in range(52):
        middle = (low + high) / 2
        if risk_band(middle)[0] == left_band:
            low = middle
        else:
            high = middle
    return high * 100

def start_analysis(values):
    st.session_state.pending_values = values
    st.session_state.loading_started = time.monotonic()
    st.session_state.analysis_error = False
    st.session_state.page = "loading"
    st.rerun()

lang = st.session_state.language
t = T[lang]
rtl = lang == "ar"
if "theme" not in st.session_state:
    st.session_state.theme = "light"
if st.session_state.get("theme_control") is None:
    st.session_state.theme_control = st.session_state.theme
top_left, top_right, theme_col = st.columns([3.2,1,1], vertical_alignment="center")
with top_left:
    st.markdown(f'<div class="hl-brand"><i class="hl-dot"></i>{t["title"]}</div>', unsafe_allow_html=True)
with top_right:
    if st.session_state.get("language_control") is None:
        st.session_state.language_control = st.session_state.language
    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Language / اللغة", ["en","ar"], key="language_control",
            default=st.session_state.language,
            format_func=lambda x: "EN" if x == "en" else "عربي",
            on_change=language_changed, label_visibility="collapsed",
        )
    else:
        st.radio(
            "Language / اللغة", ["en","ar"], key="language_control",
            index=0 if st.session_state.language == "en" else 1,
            format_func=lambda x: "EN" if x == "en" else "عربي",
            on_change=language_changed, horizontal=True, label_visibility="collapsed",
        )
with theme_col:
    st.segmented_control(
        "Theme / المظهر", ["light","dark"], key="theme_control",
        default=st.session_state.theme,
        format_func=lambda x: t["theme_light"] if x == "light" else t["theme_dark"],
        on_change=theme_changed, label_visibility="collapsed",
    )
lang = st.session_state.language
t = T[lang]
rtl = lang == "ar"
st.markdown(f'<div class="hl-rtl-marker {"rtl" if rtl else "ltr"}"></div>',unsafe_allow_html=True)
st.markdown(f'<div class="theme-marker theme-{st.session_state.theme}"></div>', unsafe_allow_html=True)

is_results_step = st.session_state.page in ("loading","results","recommendations","error")
with st.container():
    st.markdown(f'<div class="hl-stepper-marker {"results" if is_results_step else "input"}"></div>',unsafe_allow_html=True)
    step_cols = st.columns(2)
    with step_cols[0]:
        if st.button(t["step_one"], key="step_to_input", use_container_width=True,
                     type="primary" if not is_results_step else "secondary"):
            set_page("input")
            st.rerun()
    with step_cols[1]:
        if st.button(t["step_two"], key="step_to_results", use_container_width=True,
                     type="primary" if is_results_step else "secondary",
                     disabled=(st.session_state.assessment is None or st.session_state.page not in ("results","recommendations"))):
            set_page("results")
            st.rerun()

screen_name = st.session_state.page
screen_changed = screen_name != st.session_state.get("entered_screen")
if screen_changed:
    st.session_state.entered_screen = screen_name
enter_class = "hl-enter" if screen_changed else ""
screen_class = "hl-screen-enter" if screen_changed else ""

@st.cache_resource(show_spinner=False)
def get_bundle():
    return train_and_evaluate(DATA_PATH)

def _warm_bundle():
    try:
        get_bundle()
    except Exception:
        pass

if "warm_started" not in st.session_state:
    st.session_state.warm_started = True
    threading.Thread(target=_warm_bundle, daemon=True).start()

def render_disclaimer():
    band_class = {"low":"lvl-low","moderate":"lvl-mod","high":"lvl-high"}[st.session_state.assessment["band"]]
    st.markdown(
        f'<div class="hl-disclaimer {band_class}" dir="{"rtl" if rtl else "ltr"}"><b>{t["not_diagnosis"]}</b> {t["disclaimer_text"]}</div>',
        unsafe_allow_html=True,
    )

def render_skeleton():
    left,right=st.columns([0.69,1],gap="large")
    with left:
        st.markdown(
            f'<div class="hl-result {screen_class}" style="height:508px;display:flex;flex-direction:column;justify-content:center">'
            '<div class="hl-skeleton" style="width:220px;height:20px"></div>'
            '<div class="hl-spinner"></div>'
            f'<div style="text-align:center;color:var(--t2);font-size:17px;font-weight:500">{t["loading"]}</div>'
            '<div class="hl-skeleton" style="height:132px;width:78%;margin:30px 0"></div>'
            '<div class="hl-skeleton" style="height:36px;width:180px"></div>'
            '<div class="hl-skeleton" style="height:12px;width:100%;margin-top:30px"></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        sk1,sk2=st.columns(2)
        for col in (sk1,sk2):
            with col:
                st.markdown('<div class="hl-skeleton" style="height:150px;margin-top:16px"></div>',unsafe_allow_html=True)
                st.markdown('<div class="hl-skeleton" style="height:150px;margin-top:16px"></div>',unsafe_allow_html=True)
        st.markdown('<div class="hl-skeleton" style="height:176px;margin-top:16px"></div>',unsafe_allow_html=True)

def show_error():
    with st.container(border=True):
        st.markdown(
            f'<div class="hl-error {screen_class}" dir="{"rtl" if rtl else "ltr"}"><div class="hl-error-icon">!</div>'
            f'<h2>{t["error_title"]}</h2><p style="font-size:17px;line-height:26px">{t["error_body"]}</p></div>',
            unsafe_allow_html=True,
        )
        c1,c2=st.columns(2)
        with c1:
            if st.button(t["try_again"],type="primary",use_container_width=True):
                start_analysis(st.session_state.pending_values or current_values())
        with c2:
            if st.button(t["edit_answers"],type="secondary",use_container_width=True):
                st.session_state.analysis_error=False
                st.session_state.page="input"
                st.rerun()

if st.session_state.page == "input":
    st.markdown(f'<div class="{screen_class}" dir="{"rtl" if rtl else "ltr"}"><h1>{t["title"]}</h1><p class="hl-sub">{t["intro"]}</p></div>',unsafe_allow_html=True)
    profile_order=["manual","low","moderate","high"]
    invalid_keys = []
    for feature,key,minimum,maximum,step,unit in FEATURES_UI:
        missing_value = (key=="skin" and st.session_state.skin_missing) or (key=="insulin" and st.session_state.insulin_missing)
        candidate = st.session_state[f"num_{key}"]
        if not missing_value and st.session_state[f"touched_{key}"] and (candidate < minimum or candidate > maximum):
            invalid_keys.append(key)
    invalid_signature = tuple((key, st.session_state[f"num_{key}"]) for key in invalid_keys)
    shake_key = invalid_keys[0] if invalid_keys and invalid_signature != st.session_state.get("last_invalid_signature",()) else None
    st.session_state.last_invalid_signature = invalid_signature
    entered = 0
    UI_ORDER = ["glucose","bp","insulin","bmi","skin","age","preg","pedigree"]
    BY_KEY = {f[1]: f for f in FEATURES_UI}
    with st.container():
        st.markdown('<div class="hl-sheet-marker"></div>', unsafe_allow_html=True)
        for i,(feature,key,minimum,maximum,step,unit) in enumerate([BY_KEY[k] for k in UI_ORDER]):
            if i == 0:
                st.markdown(f'<div class="hl-sec"><span><i></i>{t["sec_measure"]}</span><em>{t["sec_measure_n"]}</em></div>', unsafe_allow_html=True)
            if i == 5:
                st.markdown(f'<div class="hl-sec"><span><i></i>{t["sec_body"]}</span><em>{t["sec_body_n"]}</em></div>', unsafe_allow_html=True)
            with st.container():
                unit_display = "بالسنوات" if rtl and feature == "Age" else unit
                missing = key in ("skin","insulin") and (
                    st.toggle(t["unknown"],key="skin_missing" if key=="skin" else "insulin_missing")
                    if hasattr(st,"toggle") else
                    st.checkbox(t["unknown"],key="skin_missing" if key=="skin" else "insulin_missing")
                )
                st.markdown(f'<div class="hl-field-label">{FIELD_LABEL[lang][feature]}</div>',unsafe_allow_html=True)
                if missing:
                    st.markdown(f'<div class="hl-value" style="font-size:21px;color:var(--t3)">{t["not_available"]}</div>',unsafe_allow_html=True)
                elif not st.session_state[f"touched_{key}"]:
                    value_col,unit_col=st.columns([3,1],vertical_alignment="center")
                    with value_col:
                        st.markdown('<div class="hl-value" style="color:var(--ph)">–</div>',unsafe_allow_html=True)
                    with unit_col:
                        st.markdown(f'<div class="hl-unit">{unit_display}</div>',unsafe_allow_html=True)
                else:
                    value_col,unit_col=st.columns([3,1],vertical_alignment="center")
                    with value_col:
                        st.number_input(
                            FIELD_LABEL[lang][feature],step=step,key=f"num_{key}",on_change=number_changed,args=(key,),
                            label_visibility="collapsed",
                        )
                    with unit_col:
                        st.markdown(f'<div class="hl-unit">{unit}</div>',unsafe_allow_html=True)
                    if st.session_state.profile_animation:
                        st.markdown(f'<span class="hl-fill" style="--i:{i}"></span>',unsafe_allow_html=True)
                st.slider(
                    FIELD_LABEL[lang][feature],min_value=minimum,max_value=maximum,
                    value=st.session_state[key],step=step,key=key,
                    disabled=bool(missing),label_visibility="collapsed",
                    on_change=mark_field_touched,args=(key,),
                )
                entered_now = bool(st.session_state[f"touched_{key}"]) or bool(missing)
                if entered_now: entered += 1
                value = st.session_state[f"num_{key}"]
                if not missing and key in invalid_keys:
                    shake_marker = "hl-shake-marker" if key == shake_key else ""
                    st.markdown(
                        f'<div class="hl-invalid-marker {shake_marker}"></div><div class="hl-invalid-message"><span class="hl-error-dot">!</span><span>{minimum:g}–{maximum:g}</span></div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f'<div style="display:flex;justify-content:space-between;color:var(--t3);font-size:12px"><span>{minimum:g}</span><span>{maximum:g}</span></div>',
                        unsafe_allow_html=True,
                    )
    ready = entered == 8 and not invalid_keys
    status_text = (f"{entered} / 8 {t['ready']}" if ready else f"{entered} / 8 {t['entered']}") if rtl else (f"{entered} of 8 {t['ready']}" if ready else f"{entered} of 8 {t['entered']}")
    progress_class = "ready" if ready else ""
    progress = entered / 8 * 100
    with st.container():
        st.markdown('<div class="hl-bottom-marker"></div>',unsafe_allow_html=True)
        with st.container(key="profile_head"):
            st.markdown(f'<div class="status-label hl-acc-title">{t["demo"]}</div>',unsafe_allow_html=True)
            if st.button("▴" if st.session_state.profile_open else "▾",key="profile_toggle",type="secondary"):
                st.session_state.profile_open = not st.session_state.profile_open
                st.rerun()
        st.markdown(f'<div class="hl-fold profile{" open" if st.session_state.profile_open else ""}"></div>',unsafe_allow_html=True)
        if hasattr(st,"segmented_control"):
            st.segmented_control(t["demo"],profile_order,key="profile_choice",
                format_func=lambda x: PROFILE_LABELS[lang][x],on_change=apply_profile,
                label_visibility="collapsed")
        else:
            st.radio(t["demo"],profile_order,key="profile_choice",
                format_func=lambda x: PROFILE_LABELS[lang][x],on_change=apply_profile,
                horizontal=True,label_visibility="collapsed")
        st.markdown(f'<div class="hl-fold strip{" open" if st.session_state.strip_open else ""}"></div>',unsafe_allow_html=True)
        with st.container():
            st.markdown('<div class="hl-bar-card"></div>',unsafe_allow_html=True)
            with st.container(key="bar_row"):
                bar_hint = t.get("fill_rest") or ("Fill the rest to analyze" if lang == "en" else "\u0643\u0645\u0651\u0644 \u0627\u0644\u0628\u0627\u0642\u064a \u0644\u0644\u062a\u062d\u0644\u064a\u0644")
                st.markdown(f'<div class="hl-bar-head"><span class="hl-ring">{entered}</span><span class="hl-status {"ready" if ready else ""}">{status_text}</span><span class="hl-hint">{bar_hint}</span></div>',unsafe_allow_html=True)
                if st.button("\u25b4" if st.session_state.strip_open else "\u25be",key="strip_toggle",type="secondary"):
                    st.session_state.strip_open = not st.session_state.strip_open
                    st.rerun()
                analyze_clicked = st.button(t["analyze"],type="primary",use_container_width=True,disabled=(not ready),key="analyze_btn")

    if analyze_clicked:
        start_analysis(current_values())
    st.session_state.profile_animation = False
    st.caption(t["data_note"])

elif st.session_state.page == "loading":
    loading_placeholder = st.empty()
    with loading_placeholder.container():
        render_skeleton()
    try:
        bundle = get_bundle()
        values = st.session_state.pending_values or current_values()
        probability = predict_probability(bundle,values)
        band,_ = risk_band(probability)
        remaining = .6 - (time.monotonic() - st.session_state.loading_started)
        if remaining > 0: time.sleep(remaining)
        st.session_state.assessment = {"values":values,"probability":probability,"band":band}
        st.session_state.analysis_error = False
        st.session_state.countup_enabled = True
        st.session_state.page = "results"
    except Exception:
        remaining = .6 - (time.monotonic() - st.session_state.loading_started)
        if remaining > 0: time.sleep(remaining)
        st.session_state.analysis_error = True
        st.session_state.page = "error"
    loading_placeholder.empty()
    st.rerun()

elif st.session_state.page == "error" or st.session_state.analysis_error:
    show_error()

elif st.session_state.page == "recommendations":
    result = st.session_state.assessment
    if result is None:
        st.session_state.page="input"
        st.rerun()
    band=result["band"]
    probability=float(result["probability"])
    pct=probability*100
    band_class={"low":"lvl-low","moderate":"lvl-mod","high":"lvl-high"}[band]
    active_zone={"low":"low","moderate":"mod","high":"high"}[band]
    low_edge=find_band_boundary("low","moderate")
    high_edge=find_band_boundary("moderate","high")
    st.markdown(f'<div class="{screen_class}" dir="{"rtl" if rtl else "ltr"}"><h1>{t["next_steps"]}</h1><p class="hl-sub">{t["subtitle"]}</p></div>',unsafe_allow_html=True)
    st.markdown(
        f'<div class="hl-card {band_class}" style="height:112px;padding:0 32px;display:flex;align-items:center;gap:22px">'
        f'<div class="hl-prob" style="font-size:64px;line-height:1">{pct:.1f}%</div>'
        f'<span class="hl-pill" style="opacity:1;animation:none">{t[band]}</span>'
        f'<div class="hl-meter" style="position:relative;inset:auto;flex:1;margin:0;--p:{pct:.1f}%;--wlow:{low_edge}%;--wmod:{high_edge-low_edge}%;--whigh:{100-high_edge}%">'
        f'<div class="hl-track"><div class="hl-zone low {"on" if active_zone=="low" else ""}" style="flex:{low_edge} 1 0"></div>'
        f'<div class="hl-zone mod {"on" if active_zone=="moderate" else ""}" style="flex:{high_edge-low_edge} 1 0"></div>'
        f'<div class="hl-zone high {"on" if active_zone=="high" else ""}" style="flex:{100-high_edge} 1 0"></div></div>'
        f'<div class="hl-knob" style="{"right" if rtl else "left"}:{pct}%"></div></div></div>',
        unsafe_allow_html=True,
    )
    items=recommendations(band,lang)
    for i,item in enumerate(items):
        st.markdown(
            f'<div class="hl-rec-row {band_class}" dir="{"rtl" if rtl else "ltr"}"><div class="hl-rec-num">{i+1}</div>'
            f'<div style="flex:1"><div class="hl-rec-title">{item["title"]}</div><div class="hl-rec-body">{item["message"]}</div></div>'
            f'<span class="hl-rec-tag">{t[band] if i==0 else t["advice"]}</span><span style="color:var(--t3)">›</span></div>',
            unsafe_allow_html=True,
        )
    if st.button(t["back_results"],type="secondary",use_container_width=True):
        st.session_state.page="results"
        st.session_state.recommendation_view=False
        st.rerun()
    render_disclaimer()

else:
    result=st.session_state.assessment
    if result is None:
        st.session_state.page="input"
        st.rerun()
    band=result["band"]
    probability=float(result["probability"])
    pct=probability*100
    band_class={"low":"lvl-low","moderate":"lvl-mod","high":"lvl-high"}[band]
    active_zone={"low":"low","moderate":"mod","high":"high"}[band]
    low_edge=find_band_boundary("low","moderate")
    high_edge=find_band_boundary("moderate","high")
    st.markdown(f'<div class="hl-enter" dir="{"rtl" if rtl else "ltr"}"><h1>{t["results"]}</h1><p class="hl-sub">{t["subtitle"]}</p></div>',unsafe_allow_html=True)
    left,right=st.columns([0.69,1],gap="large")
    with left:
        countup = st.session_state.countup_enabled
        rounded_tenths=int(round(pct*10))
        integer_part=rounded_tenths//10
        decimal_part=rounded_tenths%10
        number_html = (
            f'<span class="hl-count" style="--target-int:{integer_part};--target-dec:{decimal_part}" data-final="{pct:.1f}%" aria-label="{pct:.1f}%">'
            f'<span class="hl-final">{pct:.1f}%</span></span>' if countup else f'{pct:.1f}%'
        )
        st.markdown(
            f'<div class="hl-result {band_class} {enter_class}" dir="{"rtl" if rtl else "ltr"}">'
            f'<div class="hl-eyebrow">{t["estimated"]}</div>'
            f'<div class="hl-prob">{number_html}</div>'
            f'<div class="hl-pill">{t[band]}</div>'
            f'<p class="hl-sentence">{t[band+"_sentence"]}</p>'
            f'<div class="hl-meter" style="--p:{pct:.1f}%;--wlow:{low_edge}%;--wmod:{high_edge-low_edge}%;--whigh:{100-high_edge}%">'
            f'<div class="hl-track">'
            f'<div class="hl-zone low {"on" if active_zone=="low" else ""}" style="flex:{low_edge} 1 0"></div>'
            f'<div class="hl-zone mod {"on" if active_zone=="moderate" else ""}" style="flex:{high_edge-low_edge} 1 0"></div>'
            f'<div class="hl-zone high {"on" if active_zone=="high" else ""}" style="flex:{100-high_edge} 1 0"></div>'
            f'</div><div class="hl-knob"></div><div class="hl-zone-labels">'
            f'<span class="{"on" if active_zone=="low" else ""}" style="flex:{low_edge} 1 0">{t["low"]}</span>'
            f'<span class="{"on" if active_zone=="moderate" else ""}" style="flex:{high_edge-low_edge} 1 0">{t["moderate"]}</span>'
            f'<span class="{"on" if active_zone=="high" else ""}" style="flex:{100-high_edge} 1 0">{t["high"]}</span>'
            f'</div><div class="hl-caption">{t["zone_caption"]}</div></div></div>',
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(f"### {t['advice']}")
        items=recommendations(band,lang)
        rec_cols=st.columns(2)
        for i,item in enumerate(items):
            with rec_cols[i%2]:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="hl-rec-title"><span style="color:var(--acc)">●</span> {item["title"]}</div>'
                        f'<p class="hl-rec-body">{item["message"]}</p>',
                        unsafe_allow_html=True,
                    )
        if st.button(t["next_steps"],type="secondary",use_container_width=True,key="next_steps_button"):
            st.session_state.page="recommendations"
            st.session_state.recommendation_view=True
            st.rerun()
        with st.container(border=True):
            st.markdown(f"**{t['inputs']}**")
            values=result["values"]
            unit_by_feature={feature:("بالسنوات" if rtl and feature=="Age" else unit) for feature,key,minimum,maximum,step,unit in FEATURES_UI}
            chips=[]
            for feature in FEATURES:
                value=values[feature]
                shown=t["not_available"] if value is None else str(value)
                unit=unit_by_feature[feature] if value is not None else ""
                chips.append(f'<span class="hl-chip">{FIELD_LABEL[lang][feature]} <b>{shown}</b> <span class="unit">{unit}</span></span>')
            st.markdown('<div class="hl-inputs">'+''.join(chips)+'</div>',unsafe_allow_html=True)
        with st.expander(t["model"]):
            bundle=get_bundle()
            st.write(f'**{t["selected"]}:** {bundle["model_name"]}')
            metric_list=[("accuracy",t["accuracy"]),("precision",t["precision"]),("recall",t["recall"]),("f1",t["f1"]),("roc_auc",t["auc"])]
            metric_cols=st.columns(5)
            for col,(key,label) in zip(metric_cols,metric_list):
                col.metric(label,f'{bundle["metrics"][key]*100:.1f}%')
            for row in bundle["comparisons"]:
                st.write(f'{row["model"]} — CV ROC-AUC: {row["cv_roc_auc"]:.3f}')
    if st.button(t["back"],type="secondary",use_container_width=True):
        st.session_state.page="input"
        st.rerun()
    render_disclaimer()
    if st.session_state.countup_enabled:
        st.session_state.countup_enabled=False

st.markdown(f'<div class="hl-footer">{t["footer"]}</div>',unsafe_allow_html=True)
