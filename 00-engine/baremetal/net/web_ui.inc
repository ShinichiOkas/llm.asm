; ============================================================================
; net/web_ui.inc - Embedded Dark-Mode llm.asm Bare-Metal Web Chat UI
;
; Served straight from x86-64 Ring-0 assembly on GET /. Zero external CDNs,
; console-supplied bearer authentication, and real-time SSE token streaming!
; Single-quoted NASM lines preserve JS backslashes literally.
; ============================================================================

%include "gpu_strings.inc"

k_web_ui_html:
db '<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">',10
db '<meta name="viewport" content="width=device-width,initial-scale=1">',10
db '<title>llm.asm :: Bare-Metal Ring-0 Chat</title>',10
db '<style>',10
db ':root{--bg:#090d14;--panel:#0f1520;--chat:#0d1117;--bar:#131b29;--bdr:#243247;--cyan:#38bdf8;--teal:#22d3ee;--grn:#4ade80;--amb:#f59e0b;--txt:#e6edf3;--mut:#7d8ea3}',10
db '*{box-sizing:border-box;margin:0;padding:0}',10
db 'body{background:var(--bg);color:var(--txt);font:14px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;height:100vh;display:flex;flex-direction:column}',10
db 'header{background:var(--bar);border-bottom:2px solid var(--cyan);padding:12px 18px;display:flex;align-items:center;gap:14px;flex-wrap:wrap}',10
db '.brand{font-size:20px;font-weight:700;color:var(--cyan);letter-spacing:.5px}',10
db '.pill{font-size:11px;padding:2px 8px;border:1px solid var(--cyan);border-radius:4px;color:var(--teal);background:#1a2639}',10
db '.sub{color:var(--mut);font-size:12px}',10
db '.hw{margin-left:auto;display:flex;gap:10px;align-items:center;font-size:12px;flex-wrap:wrap}',10
db '.stat{background:var(--panel);border:1px solid var(--bdr);border-radius:5px;padding:3px 9px;color:var(--txt)}',10
db '.stat b{color:var(--grn)} .stat .cy{color:var(--cyan)} .stat .am{color:var(--amb)}',10
db '#log{flex:1;overflow-y:auto;padding:18px;max-width:960px;width:100%;margin:0 auto;display:flex;flex-direction:column;gap:14px}',10
db '.msg{padding:12px 15px;border-radius:8px;border:1px solid var(--bdr);white-space:pre-wrap;word-break:break-word}',10
db '.msg.user{background:#131f30;border-color:#264060;align-self:flex-end;max-width:85%}',10
db '.msg.asst{background:var(--panel);align-self:stretch}',10
db '.role{font-size:11px;font-weight:700;margin-bottom:5px;letter-spacing:.5px}',10
db '.user .role{color:var(--grn)} .asst .role{color:var(--cyan)}',10
db '.meta{margin-top:8px;font-size:11px;color:var(--amb)}',10
db 'footer{background:var(--bar);border-top:1px solid var(--bdr);padding:12px 18px}',10
db '.bar{max-width:960px;margin:0 auto;display:flex;gap:10px;align-items:flex-end}',10
db 'textarea{flex:1;background:var(--chat);color:var(--txt);border:1px solid var(--bdr);border-radius:6px;padding:10px 12px;font:inherit;resize:none;min-height:44px;max-height:140px;outline:none}',10
db 'textarea:focus{border-color:var(--cyan)}',10
db 'button,select{background:#162235;color:var(--txt);border:1px solid var(--bdr);border-radius:6px;padding:10px 14px;font:inherit;cursor:pointer}',10
db 'button.pri{background:#0c4a6e;border-color:var(--cyan);color:#fff;font-weight:700}',10
db 'button:disabled{opacity:.45;cursor:not-allowed}',10
db '</style></head><body>',10
db '<header>',10
db '<span class="brand">llm.asm</span>',10
db '<span class="pill">ZERO-LINUX RING-0</span>',10
db '<span class="sub">Pure x86-64 NASM TCP/IP + ', GPU_SM, ' SASS</span>',10
db '<label class="hw">Boot token (/net) <input type="password" id="token" autocomplete="off" size="32"></label>',10
db '</header>',10
db '<main id="log"><div class="msg asst"><div class="role">LLM.ASM :: RING-0 OS</div>',10
db 'Connected straight to bare-metal x86-64 NASM over Intel e1000 LAN. No Linux kernel, no nvidia.ko, no CUDA, no C.</div></main>',10
db '<footer><div class="bar">',10
db '<textarea id="in" rows="1" placeholder="Ask bare-metal llm.asm on ', GPU_CARD, '... (Enter to send)"></textarea>',10
db '<select id="mt"><option value="256">256 tok</option><option value="512" selected>512 tok</option><option value="1024">1024 tok</option></select>',10
db '<button id="clr" title="Reset conversation">Clear</button>',10
db '<button id="go" class="pri">Send</button>',10
db '</div></footer>',10
db '<script>',10
db 'const log=document.getElementById("log"),inp=document.getElementById("in"),go=document.getElementById("go"),clr=document.getElementById("clr"),mt=document.getElementById("mt");',10
db 'let msgs=[],busy=false,modelName="llm.asm";',10
db 'function addMsg(cls,lbl,txt){const d=document.createElement("div");d.className="msg "+cls;const r=document.createElement("div");r.className="role";r.textContent=lbl;const b=document.createElement("div");b.textContent=txt;d.append(r,b);log.append(d);log.scrollTop=log.scrollHeight;return {d,b};}',10
db 'async function send(){const t=inp.value.trim();if(!t||busy)return;busy=true;go.disabled=true;inp.value="";',10
db 'msgs.push({role:"user",content:t});addMsg("user","YOU",t);',10
db 'const ui=addMsg("asst",modelName,"");const t0=performance.now();let acc="",toks=0;',10
db 'try{const res=await fetch("/v1/chat/completions",{method:"POST",headers:{"Content-Type":"application/json","Authorization":"Bearer "+document.getElementById("token").value},',10
db 'body:JSON.stringify({model:modelName,messages:msgs,max_tokens:parseInt(mt.value,10),stream:true})});',10
db 'if(!res.ok)throw Error(res.status===401?"Check the boot token from /net":"HTTP "+res.status);',10
db 'const rd=res.body.getReader(),dec=new TextDecoder();let buf="";',10
db 'while(true){const{value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});',10
db 'let nl;while((nl=buf.indexOf("\n"))>=0){const ln=buf.slice(0,nl).trim();buf=buf.slice(nl+1);',10
db 'if(!ln.startsWith("data:"))continue;const p=ln.slice(5).trim();if(p==="[DONE]")break;',10
db 'try{const o=JSON.parse(p);const c=o.choices&&o.choices[0]&&o.choices[0].delta&&o.choices[0].delta.content;',10
db 'if(c){acc+=c;toks++;ui.b.textContent=acc;log.scrollTop=log.scrollHeight;}}catch(_){}}}',10
db 'msgs.push({role:"assistant",content:acc});const dt=(performance.now()-t0)/1000;',10
db 'const m=document.createElement("div");m.className="meta";m.textContent=`[${toks} chunks | ${dt>0?(toks/dt).toFixed(1):"0"} tok/s]`;ui.d.append(m);',10
db '}catch(e){ui.b.textContent="Error: "+e.message;}finally{busy=false;go.disabled=false;inp.focus();}}',10
db 'go.onclick=send;clr.onclick=()=>{if(busy)return;msgs=[];log.innerHTML="";addMsg("asst","LLM.ASM","Conversation cleared.");};',10
db 'inp.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();send();}};',10
db '</script></body></html>',10
k_web_ui_html_end:
K_WEB_UI_HTML_LEN equ (k_web_ui_html_end - k_web_ui_html)
