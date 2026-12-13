#!/usr/bin/perl -pi
# Rebrand pass for text taken from upstream. Run on changed files only: perl -pi tools/rebrand.pl <files>
# Never touches Rust identifiers: skips `Kind::X`, `Format::X`, `X(`-style names, and lowercase crate names.
next if /\b(?:Kind|Format|Backend)::\w*(?:Craft)/;
s/Adobe After Effects/MG FrameBot AI/g; s/After Effects/MG FrameBot AI/g;
s/Premiere Pro/Pro NLE/g; s/Final Cut Pro/Pro NLE/g; s/DaVinci Resolve/Pro NLE/g;
s/\b(?:FilmCraft|EffectCraft|ArtCraft)(?=[A-Za-z]?\b)(?![A-Za-z_]*\s*[({:])/FrameBot AI/g;
s{https?://(?:www\.)?(?:discord\.gg|getartcraft\.com|github\.com/storytold)[^\s"')]*}{https://www.framebotai.com}g;
