#!/usr/bin/env python3
"""
Build Zero-App OS v2.1 Arcade + Short-Prompt Dataset (/mnt/ssd/data/zero-app-os/v21_arcade/).
Combines the entire v2_patch dataset (1019 gen + 1006 patch) with:
  1) QEMU-verified flagship arcade games under natural short & medium EN/RU prompts
     (flappy bird, snake, arkanoid/breakout, pong, dino, falling sand, mandelbrot,
      pacman, frogger, doodle jump, space shooter, meteor dodge, gravity flip, tetris).
  2) Fresh QEMU-verified surgical PATCH pairs mutated directly from those arcade games.
  3) Held-out validation prompts (short EN/RU) to measure true generalization.
"""
import json, os, random, sys
sys.path.insert(0, "/mnt/nvme/projects/zero-app-os/scripts")
from transformers import AutoTokenizer
from qemu_validator import QemuValidatorPool
from v2_patch_lib import apply_uasm_patches

SRC_DIR = "/mnt/ssd/data/zero-app-os/v2_patch"
OUT_DIR = "/mnt/ssd/data/zero-app-os/v21_arcade"
KERNEL = "/mnt/nvme/projects/zero-app-os/build/zero-app-os.elf"
os.makedirs(OUT_DIR, exist_ok=True)

tok = AutoTokenizer.from_pretrained("/mnt/ssd/models/minicpm5-2b/bf16")

orig_train_gen = [json.loads(l) for l in open(f"{SRC_DIR}/train_generate.jsonl") if l.strip()]
orig_train_patch = [json.loads(l) for l in open(f"{SRC_DIR}/train_patch.jsonl") if l.strip()]
orig_val_gen = [json.loads(l) for l in open(f"{SRC_DIR}/val_generate.jsonl") if l.strip()]
orig_val_patch = [json.loads(l) for l in open(f"{SRC_DIR}/val_patch.jsonl") if l.strip()]

by_id = {r["id"]: r["uasm"].strip() for r in orig_train_gen}

def load_app(path):
    return open(f"/mnt/nvme/projects/zero-app-os/{path}", encoding="utf-8").read().strip()

GOLDEN_MAP = {
    "flappy_canary": load_app("apps160/flappy_bird.uasm"),
    "flappy_pipes": by_id["runners_platform_flappy_pipes"],
    "flappy_neon": by_id["v2_ru_arcade_flappy_neon_neon"],
    "snake_gold": load_app("apps160/snake.uasm"),
    "snake_classic": by_id["snake_trails_snake_classic"],
    "arkanoid_gold": load_app("apps160/arkanoid.uasm"),
    "breakout_twin": by_id["v2_arcade_breakout_twin_ball_neon"],
    "pong_ai": by_id["arkanoid_pong_pong_ai"],
    "dino_runner": by_id["runners_platform_dino_runner"],
    "falling_sand": load_app("apps160/falling_sand.uasm"),
    "mandelbrot": load_app("apps160/mandelbrot.uasm"),
    "pacman": by_id["v2_arcade_extra_pac_maze_bold"],
    "frogger": by_id["puzzles_collect_frogger_4lane"],
    "doodle_jump": by_id["v2_arcade_platform_dodge_doodle_jump_neon"],
    "space_shooter": by_id["v2_arcade_shooter_galaga_dive_pulse"],
    "meteor_dodge": by_id["shooters_dodge_meteor_dodge"],
    "gravity_flip": by_id["runners_platform_gravity_flip"],
    "tetris": by_id["v2_arcade_extra_mini_tetris_neon"],
}

# Natural short & medium prompts mapped to verified golden implementations.
# Flappy Bird gets the rich 18-color Canary Crossing implementation across natural EN/RU prompts!
ARCADE_SPECS = [
    ("flappy_canary", "flappy_arcade", [
        "flappy bird",
        "Flappy Bird",
        "flappy",
        "Flappy",
        "flappy bird game",
        "make flappy bird",
        "create flappy bird",
        "write flappy bird",
        "playable flappy bird",
        "flappy bird with green pipes",
        "flappy bird space to flap",
        "retro flappy bird",
        "flappy bird on 160x120",
        "Flappy bird on 160x120: gravity pulls bird down, Action flaps upward, scrolling green pipe gap moves left.",
        "Flappy bird game on 160x120: yellow bird falls, Action flaps up, green pipes scroll left.",
        "Flappy-style bird on 160x120: gravity pulls yellow bird down, Action flaps upward, scrolling green vertical pipe with gap moves left.",
        "флэппи берд",
        "флаппи берд",
        "сделай flappy bird",
        "сделай флэппи берд",
        "игра flappy bird",
        "Flappy Bird на 160x120: жёлтая птица падает под гравитацией, Action подбрасывает вверх, зелёные трубы с проёмом едут влево.",
        "птичка летит между зелёных труб, Space взмах",
        "flappy bird with sky, ground, pipes and restart",
    ]),
    ("flappy_neon", "flappy_arcade", [
        "neon flappy bird",
        "cyberpunk flappy bird",
        "неоновая flappy птица",
        "неоновый флэппи берд",
    ]),
    ("snake_gold", "snake_arcade", [
        "snake",
        "Snake",
        "snake game",
        "make snake",
        "classic snake",
        "playable snake",
        "змейка",
        "игра змейка",
        "сделай змейку",
        "классическая змейка",
    ]),
    ("arkanoid_gold", "arkanoid_arcade", [
        "arkanoid",
        "Arkanoid",
        "arkanoid game",
        "make arkanoid",
        "brick breaker",
        "арканоид",
        "сделай арканоид",
        "игра арканоид",
    ]),
    ("breakout_twin", "breakout_arcade", [
        "breakout",
        "Breakout",
        "breakout game",
        "twin ball breakout",
        "брейкаут",
        "разбей кирпичи мячом",
    ]),
    ("pong_ai", "pong_arcade", [
        "pong",
        "Pong",
        "pong game",
        "make pong",
        "classic pong",
        "ping pong",
        "понг",
        "пинг понг",
        "сделай понг",
        "игра понг",
    ]),
    ("dino_runner", "dino_arcade", [
        "dino",
        "dino runner",
        "chrome dino",
        "t-rex runner",
        "jumping dino game",
        "динозавр",
        "дино раннер",
        "игра про динозавра",
    ]),
    ("falling_sand", "sand_arcade", [
        "falling sand",
        "sand",
        "sand simulation",
        "powder toy",
        "песок",
        "сыпучий песок",
        "симулятор песка",
    ]),
    ("mandelbrot", "mandelbrot_arcade", [
        "mandelbrot",
        "Mandelbrot",
        "mandelbrot fractal",
        "fractal",
        "мандельброт",
        "фрактал мандельброта",
    ]),
    ("pacman", "pacman_arcade", [
        "pacman",
        "pac-man",
        "Pac-Man",
        "make pacman",
        "пакман",
        "сделай пакман",
    ]),
    ("frogger", "frogger_arcade", [
        "frogger",
        "Frogger",
        "frog crossing road",
        "фроггер",
        "лягушка через дорогу",
    ]),
    ("doodle_jump", "doodle_arcade", [
        "doodle jump",
        "Doodle Jump",
        "jumping platforms",
        "дудл джамп",
        "прыгалка по платформам",
    ]),
    ("space_shooter", "shooter_arcade", [
        "space shooter",
        "space invaders",
        "galaga",
        "make space shooter",
        "космический шутер",
        "стрелялка в космосе",
    ]),
    ("meteor_dodge", "dodge_arcade", [
        "meteor dodge",
        "dodge meteors",
        "asteroid dodge",
        "уворачивайся от метеоритов",
    ]),
    ("gravity_flip", "runner_arcade", [
        "gravity flip",
        "gravity runner",
        "переворот гравитации",
    ]),
    ("tetris", "tetris_arcade", [
        "tetris",
        "Tetris",
        "mini tetris",
        "make tetris",
        "тетрис",
        "сделай тетрис",
        "игра тетрис",
    ]),
]

# Repeat high-value short arcade prompts 2x (Flappy 3x) so 2-epoch soft SFT learns them cleanly
# alongside 1019 general v2 prompts without forgetting!
new_gen_rows = []
for key, fam, plist in ARCADE_SPECS:
    code = GOLDEN_MAP[key]
    ntok = len(tok.encode(code, add_special_tokens=False))
    reps = 3 if key == "flappy_canary" else (2 if key in ("snake_gold", "arkanoid_gold", "pong_ai", "dino_runner", "tetris", "pacman", "space_shooter") else 1)
    for rep in range(reps):
        for idx, pr in enumerate(plist):
            new_gen_rows.append({
                "id": f"v21_{key}_{idx}_r{rep}",
                "family": fam,
                "split": "train",
                "prompt": pr,
                "uasm": code,
                "tokens_minicpm5": ntok,
                "insns": len([l for l in code.splitlines() if l.strip() and not l.strip().endswith(":")]),
                "code_bytes": len(code),
                "reward": 1.0,
                "png_path": "",
                "repaired": False,
            })

# Build QEMU-verified surgical PATCH pairs for our top arcade games!
patch_targets = [
    ("flappy_canary", "flappy bird"),
    ("flappy_canary", "Flappy Bird"),
    ("flappy_canary", "флэппи берд"),
    ("flappy_canary", "flappy bird game"),
    ("flappy_pipes", "flappy bird with pipes"),
    ("snake_gold", "snake"),
    ("snake_gold", "змейка"),
    ("arkanoid_gold", "arkanoid"),
    ("pong_ai", "pong"),
    ("dino_runner", "dino runner"),
    ("pacman", "pacman"),
    ("space_shooter", "space shooter"),
    ("frogger", "frogger"),
    ("doodle_jump", "doodle jump"),
    ("falling_sand", "falling sand"),
]

def mutate_program(code):
    """Create 4 clean single-line mutations -> real Ring-0 fault / asm_err."""
    lines = code.splitlines()
    muts = []
    # 1. #PF unmapped arena read right after mov rbp,0x10100000
    for i, ln in enumerate(lines):
        if "mov rbp,0x10100000" in ln:
            bad = lines[:i+1] + ["mov eax,[rbp+0x1FF000]"] + lines[i+1:]
            patch = f"PATCH {i+2} {i+2}\nEND\n"
            muts.append(("pf_arena_oob", "\n".join(bad), patch))
            break
    # 2. #PF framebuffer guard page write before xor eax,eax / jmp exit
    for i in range(len(lines)-1, 0, -1):
        if lines[i].strip() == "xor eax,eax":
            bad = lines[:i] + ["mov dword [r15+0x13000],0xFF00FF"] + lines[i:]
            patch = f"PATCH {i+1} {i+1}\nEND\n"
            muts.append(("pf_fb_guard", "\n".join(bad), patch))
            break
    # 3. #UD invalid opcode inside render/update
    mid = max(5, len(lines)//3)
    bad3 = lines[:mid] + ["ud2"] + lines[mid:]
    patch3 = f"PATCH {mid+1} {mid+1}\nEND\n"
    muts.append(("ud_fault", "\n".join(bad3), patch3))
    # 4. uasm assembly error (typo on a mov instruction -> surgical 1-line replace)
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("mov eax,") and i > 4:
            bad4 = lines[:i] + ["movz eax, 999999"] + lines[i+1:]
            patch4 = f"PATCH {i+1} {i+1}\n{ln}\nEND\n"
            muts.append(("asm_err_typo", "\n".join(bad4), patch4))
            break
    return muts

cand_patches = []
for key, pr in patch_targets:
    code = GOLDEN_MAP[key]
    for kind, broken, ptxt in mutate_program(code):
        repaired = apply_uasm_patches(broken, ptxt)
        if repaired is not None and repaired.strip() == code.strip():
            cand_patches.append((key, pr, kind, broken, ptxt, repaired))

print(f"Validating {len(cand_patches)} candidate arcade PATCH pairs in pure-ASM QEMU...", flush=True)
pool = QemuValidatorPool(KERNEL, n_workers=6)
try:
    before_res = pool.evaluate_batch([{"src": x[3], "n_frames": 60} for x in cand_patches])
    after_res = pool.evaluate_batch([{"src": x[5], "n_frames": 60} for x in cand_patches])
finally:
    pool.close()

new_patch_rows = []
for (key, pr, kind, broken, ptxt, repaired), rb, ra in zip(cand_patches, before_res, after_res):
    if rb.passed or not ra.passed:
        continue
    if rb.status == "asm_err":
        obs = f"UASM ASSEMBLY ERROR at line {rb.err_line}: {rb.err_msg}"
    elif rb.status == "fault":
        if rb.fault_name == "#PF":
            obs = f"HARDWARE #PF at RIP={rb.fault_rip} (line {rb.err_line}) on frame {rb.fault_frame} CR2={rb.fault_cr2} ERR={rb.fault_err}."
        else:
            obs = f"HARDWARE {rb.fault_name} at RIP={rb.fault_rip} (line {rb.err_line}) on frame {rb.fault_frame}."
    else:
        continue
    new_patch_rows.append({
        "id": f"v21_patch_{key}_{kind}_{len(new_patch_rows)}",
        "split": "train",
        "source_type": f"v21_arcade_{kind}",
        "failure_class": kind,
        "family": f"v21_{key}",
        "prompt": pr,
        "broken_uasm": broken,
        "observation": obs,
        "patch_text": ptxt,
        "repaired_uasm": repaired,
        "tokens_patch_minicpm5": len(tok.encode(ptxt, add_special_tokens=False)),
    })

print(f"Verified {len(new_patch_rows)} / {len(cand_patches)} arcade PATCH pairs!", flush=True)

# Write combined v21_arcade datasets
all_train_gen = orig_train_gen + new_gen_rows
all_train_patch = orig_train_patch + new_patch_rows
random.Random(42).shuffle(all_train_gen)
random.Random(42).shuffle(all_train_patch)

# Held-out validation prompts (UNSEEN short prompts for arcade games!)
heldout_val_gen = orig_val_gen + [
    {"id": "v21_val_flappy_1", "family": "flappy_arcade", "split": "val", "prompt": "build flappy bird", "uasm": GOLDEN_MAP["flappy_canary"], "tokens_minicpm5": 1593, "reward": 1.0},
    {"id": "v21_val_flappy_2", "family": "flappy_arcade", "split": "val", "prompt": "запусти flappy bird", "uasm": GOLDEN_MAP["flappy_canary"], "tokens_minicpm5": 1593, "reward": 1.0},
    {"id": "v21_val_snake_1", "family": "snake_arcade", "split": "val", "prompt": "build snake game", "uasm": GOLDEN_MAP["snake_gold"], "tokens_minicpm5": 1137, "reward": 1.0},
    {"id": "v21_val_pong_1", "family": "pong_arcade", "split": "val", "prompt": "play pong", "uasm": GOLDEN_MAP["pong_ai"], "tokens_minicpm5": 1311, "reward": 1.0},
    {"id": "v21_val_dino_1", "family": "dino_arcade", "split": "val", "prompt": "play dino runner", "uasm": GOLDEN_MAP["dino_runner"], "tokens_minicpm5": 1303, "reward": 1.0},
    {"id": "v21_val_tetris_1", "family": "tetris_arcade", "split": "val", "prompt": "build tetris", "uasm": GOLDEN_MAP["tetris"], "tokens_minicpm5": 2522, "reward": 1.0},
]

def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

dump(f"{OUT_DIR}/train_generate.jsonl", all_train_gen)
dump(f"{OUT_DIR}/train_patch.jsonl", all_train_patch)
dump(f"{OUT_DIR}/val_generate.jsonl", heldout_val_gen)
dump(f"{OUT_DIR}/val_patch.jsonl", orig_val_patch)

# Also write a focused GRPO arcade+patch subset for fast targeted RL!
grpo_gen = new_gen_rows + orig_train_gen[:200]
grpo_patch = new_patch_rows + orig_train_patch[:200]
random.Random(42).shuffle(grpo_gen)
random.Random(42).shuffle(grpo_patch)
dump(f"{OUT_DIR}/grpo_generate.jsonl", grpo_gen)
dump(f"{OUT_DIR}/grpo_patch.jsonl", grpo_patch)

print(f"DONE! Saved v21_arcade dataset to {OUT_DIR}:")
print(f"  train_generate: {len(all_train_gen)} (orig {len(orig_train_gen)} + new {len(new_gen_rows)})")
print(f"  train_patch:    {len(all_train_patch)} (orig {len(orig_train_patch)} + new {len(new_patch_rows)})")
print(f"  val_generate:   {len(heldout_val_gen)}")
print(f"  grpo_generate:  {len(grpo_gen)} | grpo_patch: {len(grpo_patch)}")
