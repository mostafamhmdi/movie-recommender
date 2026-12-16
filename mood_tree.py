"""Three-level branching mood / vibe tree with precomputed Qwen3 vectors.

The tree taxonomy is static.  Vectors for every Level-2 branch and Level-3
leaf are built offline by ``build_mood_vectors.py`` into
``vector_store/mood_embeddings.json``.  At runtime this module only reads that
compact JSON file (zero Qwen weights are loaded) and scores the precomputed
512-dim vectors against the recommender's dual overview/plot embeddings.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from typing import Any

import numpy as np

from story_search import GENRE_BIT_LOOKUP

DEFAULT_VARIANT = "balanced"
VALID_VARIANTS = ("balanced", "hidden_gems", "acclaimed")
VARIANT_BOOST_GENRES = 1.18


class MoodTreeError(Exception):
    """Base error for mood tree lookups."""


class MoodNodeNotFound(MoodTreeError):
    """Raised when a requested mood node id does not exist."""


class MoodVectorsUnavailable(MoodTreeError):
    """Raised when mood embeddings are missing or not fully built."""


# --------------------------------------------------------------------------- #
# Taxonomy: 6 roots -> 18 branches -> 36 leaves
# --------------------------------------------------------------------------- #

ROOT_SPECS: list[dict[str, Any]] = [
    {
        "id": "mind-bending",
        "title": "Mind-Bending & Cerebral",
        "tagline": "Puzzles, paradoxes, and reality-bending ideas.",
        "accent": "#7aa2ff",
        "branches": [
            {
                "id": "mind-time-reality",
                "title": "Time & Reality",
                "tagline": "Clocks, loops, and worlds that slip.",
                "query_text": (
                    "A mind-bending science fiction thriller where time bends, realities overlap, "
                    "and characters question memory, causality, identity, and what is actually real in a shifting world."
                ),
                "boost_genres": ["Science Fiction", "Thriller", "Mystery"],
                "leaves": [
                    {
                        "id": "leaf-time-loops",
                        "title": "Time Loops & Paradoxes",
                        "tagline": "Clocks that fold back on themselves.",
                        "query_text": (
                            "A mind-bending science fiction thriller about time loops, temporal "
                            "paradoxes, repeating days, and characters trapped by causality who must "
                            "solve the puzzle of their own timeline before reality unravels."
                        ),
                        "boost_genres": ["Science Fiction", "Thriller", "Mystery"],
                    },
                    {
                        "id": "leaf-dream-worlds",
                        "title": "Dream Worlds & Simulated Reality",
                        "tagline": "Reality is a layer you can peel.",
                        "query_text": (
                            "A cerebral science fiction mystery exploring dreams within dreams, "
                            "simulated realities, artificial memories, and shifting layers of "
                            "consciousness where nothing is quite what it seems."
                        ),
                        "boost_genres": ["Science Fiction", "Thriller", "Mystery", "Action"],
                    },
                ],
            },
            {
                "id": "mind-clever-puzzles",
                "title": "Clever Puzzles",
                "tagline": "Twists, heists, and elegant traps.",
                "query_text": (
                    "A clever, tightly plotted mystery or crime thriller built around intricate "
                    "puzzles, elaborate plans, secret identities, and satisfying twists that reward "
                    "close attention from the very first scene."
                ),
                "boost_genres": ["Mystery", "Thriller", "Crime"],
                "leaves": [
                    {
                        "id": "leaf-twist-mysteries",
                        "title": "Twist-Ending Mysteries",
                        "tagline": "The final scene reframes everything.",
                        "query_text": (
                            "A clever mystery thriller built around detective work, secret identities, "
                            "unreliable memories, and a shocking final twist that recontextualizes "
                            "every clue in the story with a devastating final reveal."
                        ),
                        "boost_genres": ["Mystery", "Thriller", "Crime"],
                    },
                    {
                        "id": "leaf-heists-cons",
                        "title": "High-Stakes Heists & Cons",
                        "tagline": "Impossible plans, perfect timing, one flaw.",
                        "query_text": (
                            "A sleek crime thriller about elaborate heists, con artists, meticulous "
                            "plans, double crosses, and a crew racing against the clock when an "
                            "impossible job spirals out of control."
                        ),
                        "boost_genres": ["Crime", "Thriller", "Action"],
                    },
                ],
            },
            {
                "id": "mind-philosophical-scifi",
                "title": "Philosophical Sci-Fi",
                "tagline": "Big questions in quiet futures.",
                "query_text": (
                    "A contemplative science fiction drama asking big philosophical questions about "
                    "consciousness, identity, loneliness, technology, and what makes us human, told "
                    "with patience, atmosphere, and quiet visual elegance."
                ),
                "boost_genres": ["Science Fiction", "Drama", "Mystery"],
                "leaves": [
                    {
                        "id": "leaf-quiet-space",
                        "title": "Quiet Existential Space",
                        "tagline": "Silence, stars, and what it means to be.",
                        "query_text": (
                            "A contemplative science fiction drama set in deep space or near-future "
                            "solitude, exploring loneliness, mortality, memory, and what makes us "
                            "human through slow, atmospheric storytelling."
                        ),
                        "boost_genres": ["Science Fiction", "Drama"],
                    },
                    {
                        "id": "leaf-ai-loneliness",
                        "title": "AI, Consciousness & Loneliness",
                        "tagline": "Machines that wonder if we are real.",
                        "query_text": (
                            "A thoughtful science fiction drama about artificial intelligence, "
                            "consciousness, identity, loneliness, and human connection, where "
                            "technology mirrors our deepest fears and quiet longing for meaning."
                        ),
                        "boost_genres": ["Science Fiction", "Drama", "Thriller"],
                    },
                ],
            },
        ],
    },
    {
        "id": "tense-adrenaline",
        "title": "Tense & Adrenaline",
        "tagline": "Pressure, danger, and relentless forward motion.",
        "accent": "#ff8a5c",
        "branches": [
            {
                "id": "tense-claustrophobic",
                "title": "Claustrophobic Survival",
                "tagline": "No way out but through.",
                "query_text": (
                    "A tense survival thriller about people trapped in hostile, confined spaces or "
                    "hunted across dangerous terrain, fighting exhaustion, fear, and dwindling "
                    "resources with relentless urgency."
                ),
                "boost_genres": ["Thriller", "Action", "Adventure"],
                "leaves": [
                    {
                        "id": "leaf-trapped-space-sea",
                        "title": "Trapped in Space, Sea or Bunkers",
                        "tagline": "Tight walls, rising water, ticking air.",
                        "query_text": (
                            "A tense survival thriller about people trapped in a spacecraft, "
                            "submarine, bunker, or isolated underwater station, fighting dwindling "
                            "oxygen, mechanical failures, rising panic, and claustrophobic danger."
                        ),
                        "boost_genres": ["Thriller", "Science Fiction", "Horror", "Action"],
                    },
                    {
                        "id": "leaf-manhunts-escapes",
                        "title": "Relentless Manhunts & Escapes",
                        "tagline": "Run first, breathe later.",
                        "query_text": (
                            "A relentless chase thriller about fugitives on the run, manhunts, prison "
                            "breaks, and desperate escapes across cities or wilderness while ruthless "
                            "pursuers close in from every side."
                        ),
                        "boost_genres": ["Thriller", "Action", "Crime"],
                    },
                ],
            },
            {
                "id": "tense-underworld",
                "title": "Gritty Underworld",
                "tagline": "Neon streets and compromised souls.",
                "query_text": (
                    "A gritty crime thriller set in a dangerous underworld of corrupt cities, "
                    "criminals, detectives, and moral compromises, where loyalty is fragile and "
                    "violence simmers beneath every deal."
                ),
                "boost_genres": ["Crime", "Thriller", "Drama"],
                "leaves": [
                    {
                        "id": "leaf-neon-noir",
                        "title": "Neon Noir & Corrupt Cities",
                        "tagline": "Rain, neon, and bad decisions.",
                        "query_text": (
                            "A moody neo-noir crime thriller in rain-slicked neon cities, following "
                            "detectives, hitmen, or drifters through corruption, dangerous women, and "
                            "moral compromises in a shadowy underworld."
                        ),
                        "boost_genres": ["Crime", "Thriller", "Film Noir", "Mystery"],
                    },
                    {
                        "id": "leaf-moral-decay-crime",
                        "title": "Moral Decay & Crime Epics",
                        "tagline": "Power corrodes from the inside.",
                        "query_text": (
                            "A sweeping crime drama epic about organized crime, loyalty, betrayal, "
                            "ambition, and moral decay, tracing how men and families gain power and "
                            "lose their souls in the underworld."
                        ),
                        "boost_genres": ["Crime", "Drama", "Thriller"],
                    },
                ],
            },
            {
                "id": "tense-fast-punchy",
                "title": "Fast & Punchy (<105m)",
                "tagline": "Lean, mean, and over before you blink.",
                "max_duration": 105,
                "query_text": (
                    "A lean, fast-paced action or thriller film under one hundred five minutes, "
                    "tightly plotted with punchy pacing, sharp stakes, relentless momentum, and no wasted scenes."
                ),
                "boost_genres": ["Action", "Thriller", "Crime"],
                "leaves": [
                    {
                        "id": "leaf-single-night",
                        "title": "Single-Night Spirals",
                        "tagline": "One night to ruin everything.",
                        "max_duration": 105,
                        "query_text": (
                            "A tight, fast-paced thriller unfolding over a single night, where a "
                            "simple plan or chance encounter spirals into chaos, chases, and "
                            "escalating danger before sunrise."
                        ),
                        "boost_genres": ["Thriller", "Crime", "Mystery"],
                    },
                    {
                        "id": "leaf-action-revenge",
                        "title": "Tight Action & Revenge",
                        "tagline": "Short fuse, sharp elbows.",
                        "max_duration": 105,
                        "query_text": (
                            "A lean, hard-hitting action thriller about revenge, a lone warrior, "
                            "brutal fights, and a brisk mission with no wasted scenes, driven by "
                            "urgency and relentless physical stakes."
                        ),
                        "boost_genres": ["Action", "Thriller", "Crime"],
                    },
                ],
            },
        ],
    },
    {
        "id": "melancholy-atmospheric",
        "title": "Melancholy & Atmospheric",
        "tagline": "Quiet ache, rain, and remembered light.",
        "accent": "#7fb6c9",
        "branches": [
            {
                "id": "mel-rainy-solitude",
                "title": "Rainy Nights & Solitude",
                "tagline": "Alone together in a wet city.",
                "query_text": (
                    "An atmospheric, melancholic drama or romance about lonely people in rain-lit "
                    "cities, quiet heartbreak, solitude, and fleeting human connection and bittersweet memory on long "
                    "nights."
                ),
                "boost_genres": ["Drama", "Romance", "Thriller"],
                "leaves": [
                    {
                        "id": "leaf-neon-lonely-cities",
                        "title": "Neon-Lit Lonely Cities",
                        "tagline": "City lights, empty rooms, late trains.",
                        "query_text": (
                            "An atmospheric drama or romantic thriller about lonely people drifting "
                            "through neon-lit cities at night, haunted by isolation, fleeting "
                            "encounters, and the quiet ache of modern urban life."
                        ),
                        "boost_genres": ["Drama", "Romance", "Thriller"],
                    },
                    {
                        "id": "leaf-quiet-heartbreak",
                        "title": "Quiet Heartbreak & Missed Chances",
                        "tagline": "What was almost said out loud.",
                        "query_text": (
                            "A tender, melancholic romance drama about missed chances, unspoken love, "
                            "separation, and the lingering ache of a relationship that could not "
                            "last, told with restraint and emotional precision."
                        ),
                        "boost_genres": ["Romance", "Drama"],
                    },
                ],
            },
            {
                "id": "mel-poetic-contemplative",
                "title": "Poetic & Contemplative",
                "tagline": "Slow cinema with a pulse.",
                "query_text": (
                    "A slow, poetic, contemplative drama about ordinary lives, memory, family, and "
                    "quiet turning points, with gentle pacing, grace, and a bittersweet sense of time "
                    "passing."
                ),
                "boost_genres": ["Drama", "Romance"],
                "leaves": [
                    {
                        "id": "leaf-autumn-dramas",
                        "title": "Slow-Burn Autumn Dramas",
                        "tagline": "Seasons change, people try to.",
                        "query_text": (
                            "A slow-burn, contemplative drama about ordinary lives, family bonds, and "
                            "quiet turning points, with poetic pacing, natural light, and a "
                            "bittersweet sense of time passing."
                        ),
                        "boost_genres": ["Drama", "Romance"],
                    },
                    {
                        "id": "leaf-nostalgic-coming-of-age",
                        "title": "Nostalgic Coming-of-Age",
                        "tagline": "The summer that made you.",
                        "query_text": (
                            "A nostalgic coming-of-age drama about adolescence, first love, "
                            "friendship, and the bittersweet end of childhood, filled with warm "
                            "memories, small rebellions, and the ache of growing up."
                        ),
                        "boost_genres": ["Drama", "Comedy", "Romance"],
                    },
                ],
            },
            {
                "id": "mel-bittersweet-beauty",
                "title": "Bittersweet Beauty",
                "tagline": "Wonder with a trace of sorrow.",
                "query_text": (
                    "A poetic, bittersweet film full of beauty and quiet sorrow, blending wonder, "
                    "magical realism, art, music, and emotional longing into an unforgettable "
                    "atmosphere of visual poetry."
                ),
                "boost_genres": ["Drama", "Fantasy", "Romance", "Music"],
                "leaves": [
                    {
                        "id": "leaf-magical-realism",
                        "title": "Magical Realism & Wonder",
                        "tagline": "The impossible, gently accepted.",
                        "query_text": (
                            "A poetic magical realism drama or fantasy about ordinary people "
                            "encountering small miracles, fables, and dreamlike wonder, blending "
                            "everyday sorrow with gentle enchantment and visual beauty."
                        ),
                        "boost_genres": ["Drama", "Fantasy", "Romance"],
                    },
                    {
                        "id": "leaf-music-art-obsession",
                        "title": "Music, Art & Obsession",
                        "tagline": "Creation as a beautiful wound.",
                        "query_text": (
                            "A lyrical drama about musicians, painters, or writers consumed by art, "
                            "creative obsession, love, and sacrifice, where beauty and "
                            "self-destruction intertwine in a bittersweet story."
                        ),
                        "boost_genres": ["Drama", "Music", "Romance"],
                    },
                ],
            },
        ],
    },
    {
        "id": "warm-uplifting",
        "title": "Warm & Uplifting",
        "tagline": "Kindness, laughter, and light at the end.",
        "accent": "#f2b65c",
        "branches": [
            {
                "id": "warm-cozy",
                "title": "Cozy Comfort",
                "tagline": "A blanket in film form.",
                "exclude_genres": ["Horror"],
                "query_text": (
                    "A warm, cozy, feel-good film about kindness, friendship, family, food, or "
                    "gentle everyday life, comforting and hopeful, with soft edges, quiet comfort, and a big heart."
                ),
                "boost_genres": ["Comedy", "Drama", "Family", "Romance"],
                "leaves": [
                    {
                        "id": "leaf-found-family",
                        "title": "Found Family & Kindness",
                        "tagline": "Strangers become home.",
                        "exclude_genres": ["Horror"],
                        "query_text": (
                            "A warm, heartwarming comedy or drama about found family, gentle "
                            "kindness, friendship, and people healing together through small "
                            "everyday acts of care, shared meals, and community."
                        ),
                        "boost_genres": ["Drama", "Comedy", "Family"],
                    },
                    {
                        "id": "leaf-food-travel-life",
                        "title": "Food, Travel & Gentle Life",
                        "tagline": "Good meals, open roads, soft days.",
                        "exclude_genres": ["Horror"],
                        "query_text": (
                            "A cozy, feel-good film about food, travel, small towns, and gentle "
                            "everyday pleasures, celebrating friendship, simple joys, and the "
                            "comfort of slowing down and easy laughter."
                        ),
                        "boost_genres": ["Comedy", "Drama", "Romance", "Adventure"],
                    },
                ],
            },
            {
                "id": "warm-inspiring",
                "title": "Inspiring Triumph",
                "tagline": "Underdogs who refuse to quit.",
                "query_text": (
                    "A rousing, inspiring, uplifting drama about underdogs, dedicated mentors, teamwork, and "
                    "overcoming impossible odds with grit, heart, hard-won perseverance, and an unwavering belief in second chances."
                ),
                "boost_genres": ["Drama", "Sport", "Comedy"],
                "leaves": [
                    {
                        "id": "leaf-underdogs-mentors",
                        "title": "Underdogs & Fierce Mentors",
                        "tagline": "Against the odds, with a coach.",
                        "query_text": (
                            "An inspiring sports or drama film about underdogs, dedicated mentors, "
                            "teamwork, and overcoming impossible odds through grit, heart, and belief "
                            "in a second chance and earned triumph."
                        ),
                        "boost_genres": ["Drama", "Sport", "Comedy"],
                    },
                    {
                        "id": "leaf-life-affirmation",
                        "title": "Bittersweet Life Affirmation",
                        "tagline": "Life is hard, and still worth it.",
                        "query_text": (
                            "A life-affirming, bittersweet drama about ordinary people facing loss, "
                            "family, and uncertainty, discovering genuine gratitude, lasting connection, quiet resilience, and hard-won hope along the way."
                        ),
                        "boost_genres": ["Drama", "Comedy", "Romance"],
                    },
                ],
            },
            {
                "id": "warm-playful",
                "title": "Playful & Whimsical",
                "tagline": "Sharp tongues and painted worlds.",
                "query_text": (
                    "A playful, witty comedy or whimsical, family-friendly animated adventure filled with charming, mischievous characters, lively humor, inventive colorful worlds, and real warmth beneath the mischief."
                ),
                "boost_genres": ["Comedy", "Animation", "Family", "Adventure"],
                "leaves": [
                    {
                        "id": "leaf-witty-comedies",
                        "title": "Sharp Witty Comedies",
                        "tagline": "Fast lines, dry eyes, big hearts.",
                        "query_text": (
                            "A sharp, witty comedy of manners and banter, full of clever dialogue, "
                            "eccentric characters, and playful misunderstandings, with warmth beneath "
                            "the sarcasm and a satisfying payoff."
                        ),
                        "boost_genres": ["Comedy", "Romance", "Drama"],
                    },
                    {
                        "id": "leaf-heartwarming-animated",
                        "title": "Heartwarming Animated Worlds",
                        "tagline": "Color, wonder, and a soft landing.",
                        "exclude_genres": ["Horror"],
                        "query_text": (
                            "A heartwarming animated adventure for all ages, featuring expressive "
                            "characters, vibrant worlds, friendship, humor, and a gentle emotional "
                            "story about courage, family, belonging, and gentle wonder."
                        ),
                        "boost_genres": ["Animation", "Family", "Adventure", "Comedy"],
                    },
                ],
            },
        ],
    },
    {
        "id": "dark-psychological",
        "title": "Dark, Psychological & Unsettling",
        "tagline": "Dread that lingers after the credits.",
        "accent": "#b07cff",
        "branches": [
            {
                "id": "dark-dread",
                "title": "Creeping Dread (No Cheap Gore)",
                "tagline": "What waits just out of sight.",
                "exclude_genres": ["Comedy"],
                "query_text": (
                    "A slow-burn psychological horror or thriller driven by creeping dread, "
                    "paranoia, eerie atmosphere, and unsettling mystery rather than cheap gore, predictable jump scares, or loud chaos."
                ),
                "boost_genres": ["Horror", "Thriller", "Mystery"],
                "leaves": [
                    {
                        "id": "leaf-paranoia-cabin-fever",
                        "title": "Paranoia & Cabin Fever",
                        "tagline": "The walls are closer than they look.",
                        "exclude_genres": ["Comedy"],
                        "query_text": (
                            "A slow-burn psychological thriller or horror about paranoia, isolation, "
                            "cabin fever, and creeping dread, where a character's grip on reality "
                            "loosens in a confined, unsettling place."
                        ),
                        "boost_genres": ["Horror", "Thriller", "Mystery"],
                    },
                    {
                        "id": "leaf-folk-mystery",
                        "title": "Folk Mystery & Eerie Towns",
                        "tagline": "Small town, old rituals, wrong smiles.",
                        "exclude_genres": ["Comedy"],
                        "query_text": (
                            "An eerie folk horror mystery about isolated villages, strange rituals, "
                            "suspicious townsfolk, and unsettling secrets hidden beneath a calm rural "
                            "surface, building atmosphere over cheap shocks."
                        ),
                        "boost_genres": ["Horror", "Mystery", "Thriller"],
                    },
                ],
            },
            {
                "id": "dark-shadow",
                "title": "Human Shadow",
                "tagline": "The enemy is in the mirror.",
                "query_text": (
                    "A dark psychological drama or thriller about ambition, guilt, obsession, "
                    "buried family secrets, and moral crisis, where the greatest danger comes from "
                    "within, in a story of inner darkness and moral compromise."
                ),
                "boost_genres": ["Thriller", "Drama", "Crime", "Mystery"],
                "leaves": [
                    {
                        "id": "leaf-toxic-ambition",
                        "title": "Toxic Ambition & Madness",
                        "tagline": "Success has a body count.",
                        "query_text": (
                            "A dark psychological drama or thriller about toxic ambition, ego, "
                            "obsession, and madness, following a driven protagonist whose pursuit of "
                            "success or perfection curdles into destruction."
                        ),
                        "boost_genres": ["Drama", "Thriller", "Crime"],
                    },
                    {
                        "id": "leaf-family-secrets",
                        "title": "Family Secrets & Moral Crisis",
                        "tagline": "Blood remembers what we bury.",
                        "query_text": (
                            "An intense family drama or mystery thriller about buried secrets, "
                            "guilt, betrayal, and moral crisis, where long-hidden truths tear apart "
                            "relationships and force impossible choices."
                        ),
                        "boost_genres": ["Drama", "Mystery", "Thriller"],
                    },
                ],
            },
            {
                "id": "dark-bleak",
                "title": "Bleak & Haunting",
                "tagline": "The weight of what people do.",
                "query_text": (
                    "A bleak, haunting drama or speculative thriller about war, survival, "
                    "authoritarian control, and human endurance under crushing circumstances, "
                    "carrying lasting emotional weight and a sobering moral gravity."
                ),
                "boost_genres": ["Drama", "War", "Science Fiction", "Thriller"],
                "leaves": [
                    {
                        "id": "leaf-anti-war-survival",
                        "title": "Anti-War & Human Survival",
                        "tagline": "No glory, only endurance.",
                        "query_text": (
                            "A haunting anti-war drama about ordinary people caught in conflict, "
                            "survival, loss, and moral endurance, showing the human cost of violence "
                            "with gravity and compassion."
                        ),
                        "boost_genres": ["War", "Drama", "History"],
                    },
                    {
                        "id": "leaf-dystopian-surveillance",
                        "title": "Dystopian Surveillance Futures",
                        "tagline": "Someone is always watching.",
                        "query_text": (
                            "A bleak dystopian science fiction thriller about surveillance states, "
                            "authoritarian control, resistance, and identity under constant "
                            "observation, exploring freedom, conformity, and the cost of defiance."
                        ),
                        "boost_genres": ["Science Fiction", "Thriller", "Drama"],
                    },
                ],
            },
        ],
    },
    {
        "id": "epic-escapist",
        "title": "Epic & Escapist",
        "tagline": "Myths, horizons, and grand adventures.",
        "accent": "#e6c36a",
        "branches": [
            {
                "id": "epic-myth",
                "title": "Myth & Adventure",
                "tagline": "Old stories, vast worlds.",
                "query_text": (
                    "A sweeping mythic or fantasy adventure about heroes, ancient powers, perilous "
                    "quests, magical kingdoms, and epic battles across vast, imaginative worlds full of wonder, danger, and colorful companions."
                ),
                "boost_genres": ["Adventure", "Fantasy", "Action", "Science Fiction"],
                "leaves": [
                    {
                        "id": "leaf-ancient-myths",
                        "title": "Ancient Myths & Heroic Quests",
                        "tagline": "Gods, monsters, and mortal courage.",
                        "query_text": (
                            "A sweeping mythic adventure about heroes, ancient prophecies, gods, "
                            "monsters, and perilous quests across strange legendary lands, driven by "
                            "courage, destiny, sacrifice, and mythic wonder."
                        ),
                        "boost_genres": ["Adventure", "Fantasy", "Action", "History"],
                    },
                    {
                        "id": "leaf-sweeping-fantasy",
                        "title": "Sweeping Fantasy Realms",
                        "tagline": "Kingdoms built on magic and fire.",
                        "query_text": (
                            "A grand fantasy adventure set in sprawling magical kingdoms, following "
                            "unlikely heroes, ancient powers, epic battles, and a perilous journey "
                            "to save or reshape their world."
                        ),
                        "boost_genres": ["Fantasy", "Adventure", "Action"],
                    },
                ],
            },
            {
                "id": "epic-grand-cinema",
                "title": "Grand Cinema",
                "tagline": "Big screens, bigger destinies.",
                "query_text": (
                    "A grand, large-scale cinematic epic with sweeping historical, mythic, or cosmic scope, featuring huge battles, vast breathtaking settings, political intrigue, romance, and larger-than-life emotional stakes."
                ),
                "boost_genres": ["History", "Drama", "War", "Adventure", "Science Fiction"],
                "leaves": [
                    {
                        "id": "leaf-historical-epics",
                        "title": "Historical Epics & Empires",
                        "tagline": "Thrones, legions, and turning points.",
                        "query_text": (
                            "A sweeping historical epic about empires, kings, revolutions, warriors, "
                            "and pivotal moments in history, featuring grand battles, political "
                            "intrigue, larger-than-life characters, and sweeping historical spectacle."
                        ),
                        "boost_genres": ["History", "Drama", "War", "Adventure"],
                    },
                    {
                        "id": "leaf-space-opera",
                        "title": "Space Opera & Cosmic Voyages",
                        "tagline": "Starships, starlight, and fate.",
                        "query_text": (
                            "A rousing space opera adventure about starships, galactic empires, "
                            "alien worlds, rebellion, and heroic voyages across the cosmos, with "
                            "wonder, danger, high-stakes destiny, and a touch of romance."
                        ),
                        "boost_genres": ["Science Fiction", "Adventure", "Action"],
                    },
                ],
            },
            {
                "id": "epic-wild-frontiers",
                "title": "Wild Frontiers",
                "tagline": "Dust, sea, and the edge of maps.",
                "query_text": (
                    "A rugged, mythic frontier adventure about outlaws, explorers, and wide open landscapes, perilous journeys, and hard-won survival at the very edge of the known world."
                ),
                "boost_genres": ["Western", "Adventure", "Action", "Drama"],
                "leaves": [
                    {
                        "id": "leaf-dusty-westerns",
                        "title": "Dusty Westerns & Outlaws",
                        "tagline": "Six guns, long shadows, hard choices.",
                        "query_text": (
                            "A rugged western about outlaws, lawmen, frontier towns, gunfights, and "
                            "moral reckoning on the dusty American frontier, filled with wide "
                            "landscapes and tough, laconic characters."
                        ),
                        "boost_genres": ["Western", "Adventure", "Action", "Drama"],
                    },
                    {
                        "id": "leaf-expeditions-unknown",
                        "title": "Expeditions Into the Unknown",
                        "tagline": "Beyond the map, into the wild.",
                        "query_text": (
                            "A thrilling expedition adventure about explorers crossing jungles, "
                            "oceans, deserts, or unmapped wilderness, facing nature, discovery, and "
                            "survival on the edge of the unknown and quiet awe."
                        ),
                        "boost_genres": ["Adventure", "Action", "Drama"],
                    },
                ],
            },
        ],
    },
]


def _make_node(
    node_id: str,
    title: str,
    tagline: str,
    level: int,
    parent_id: str | None,
    accent: str,
    children: list[str],
    query_text: str,
    spec: dict[str, Any],
) -> dict[str, Any]:
    return {
        "id": node_id,
        "title": title,
        "tagline": tagline,
        "level": level,
        "parent_id": parent_id,
        "accent": accent,
        "children": list(children),
        "query_text": str(query_text or ""),
        "boost_genres": list(spec.get("boost_genres") or []),
        "exclude_genres": list(spec.get("exclude_genres") or []),
        "max_duration": spec.get("max_duration"),
        "year_min": spec.get("year_min"),
        "year_max": spec.get("year_max"),
    }


def _build_nodes() -> dict[str, dict[str, Any]]:
    nodes: dict[str, dict[str, Any]] = {}
    for root in ROOT_SPECS:
        rid = root["id"]
        branch_ids = [b["id"] for b in root["branches"]]
        nodes[rid] = _make_node(
            rid,
            root["title"],
            root["tagline"],
            1,
            None,
            root["accent"],
            branch_ids,
            root.get("query_text", ""),
            root,
        )
        for branch in root["branches"]:
            bid = branch["id"]
            leaf_ids = [leaf["id"] for leaf in branch["leaves"]]
            nodes[bid] = _make_node(
                bid,
                branch["title"],
                branch["tagline"],
                2,
                rid,
                root["accent"],
                leaf_ids,
                branch["query_text"],
                branch,
            )
            for leaf in branch["leaves"]:
                lid = leaf["id"]
                nodes[lid] = _make_node(
                    lid,
                    leaf["title"],
                    leaf["tagline"],
                    3,
                    bid,
                    root["accent"],
                    [],
                    leaf["query_text"],
                    leaf,
                )
    return nodes


MOOD_NODES: dict[str, dict[str, Any]] = _build_nodes()
MOOD_ROOTS: list[str] = [
    node_id for node_id, node in MOOD_NODES.items() if node["level"] == 1
]
ENCODED_NODE_IDS: list[str] = [
    node_id for node_id, node in MOOD_NODES.items() if node["level"] in (2, 3)
]


def _genre_bits_from_raw(raw: Any) -> int:
    if not raw:
        return 0
    mask = 0
    for part in str(raw).split(","):
        bit = GENRE_BIT_LOOKUP.get(part.strip().lower())
        if bit is not None:
            mask |= 1 << bit
    return mask


def _genre_bits(names: list[str] | None) -> int:
    mask = 0
    for name in names or []:
        bit = GENRE_BIT_LOOKUP.get(str(name).strip().lower())
        if bit is not None:
            mask |= 1 << bit
    return mask


def _round(value: Any, ndigits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return None


class MoodTreeEngine:
    """Precomputed vector mood recommendation engine (no Qwen at runtime)."""

    def __init__(
        self,
        engine: Any,
        base_dir: str | None = None,
        vector_path: str | None = None,
    ) -> None:
        self.engine = engine
        self.base_dir = base_dir or getattr(
            engine, "base_dir", os.path.dirname(os.path.abspath(__file__))
        )
        self.db_path = getattr(
            engine, "db_path", os.path.join(self.base_dir, "movies.db")
        )
        self.vector_path = vector_path or os.path.join(
            self.base_dir, "vector_store", "mood_embeddings.json"
        )
        self._vectors: dict[str, np.ndarray] = {}
        self.vectors_ready: bool = False
        self.load_error: str | None = None
        self.load_ms: float = 0.0

        self._meta_lock = threading.Lock()
        self._years: np.ndarray | None = None
        self._genre_mask: np.ndarray | None = None
        self._votes: np.ndarray | None = None
        self._ratings: np.ndarray | None = None

        self._load_vectors()

    # ------------------------------------------------------------- vector load
    def _load_vectors(self) -> None:
        started = time.perf_counter()
        dim = int(getattr(self.engine, "dim", 0) or 0)
        try:
            with open(self.vector_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if not isinstance(raw, dict):
                raise ValueError("mood embedding file is not a JSON object")
            vectors: dict[str, np.ndarray] = {}
            for node_id in ENCODED_NODE_IDS:
                values = raw.get(node_id)
                if values is None:
                    continue
                arr = np.asarray(values, dtype=np.float32).ravel()
                if dim and arr.shape[0] != dim:
                    continue
                norm = float(np.linalg.norm(arr))
                if norm > 1e-9:
                    arr = arr / norm
                vectors[node_id] = arr.astype(np.float32, copy=False)
            self._vectors = vectors
            self.vectors_ready = all(
                node_id in vectors for node_id in ENCODED_NODE_IDS
            )
            self.load_error = None
        except (OSError, ValueError, TypeError) as exc:
            self._vectors = {}
            self.vectors_ready = False
            self.load_error = str(exc)
        finally:
            self.load_ms = round((time.perf_counter() - started) * 1000.0, 2)

    def status(self) -> dict[str, Any]:
        return {
            "vectors_ready": bool(self.vectors_ready),
            "vector_count": len(self._vectors),
            "required_count": len(ENCODED_NODE_IDS),
            "node_count": len(MOOD_NODES),
            "load_ms": self.load_ms,
            "error": self.load_error,
        }

    # ---------------------------------------------------------------- metadata
    def warm_meta(self) -> None:
        """Preload year/genre/vote/rating arrays off the request path."""
        if self._years is not None or not getattr(self.engine, "ready", False):
            return

        def _run() -> None:
            try:
                self._ensure_meta()
            except Exception:  # pragma: no cover - best-effort warmup
                pass

        threading.Thread(target=_run, name="mood-meta-warm", daemon=True).start()

    def _ensure_meta(self) -> None:
        with self._meta_lock:
            if self._years is not None:
                return
            n = int(self.engine.v2m.shape[0])
            years = np.zeros(n, dtype=np.int32)
            genre_mask = np.zeros(n, dtype=np.uint32)
            votes = np.zeros(n, dtype=np.int32)
            ratings = np.zeros(n, dtype=np.float32)
            conn = sqlite3.connect(self.db_path, timeout=15.0)
            try:
                cur = conn.execute(
                    "SELECT vector_idx, year, genre, imdb_voting, imdb_rating FROM movies"
                )
                for vi, year, genre, voting, rating in cur:
                    if vi is None:
                        continue
                    vi = int(vi)
                    if vi < 0 or vi >= n:
                        continue
                    years[vi] = int(year or 0)
                    genre_mask[vi] = np.uint32(_genre_bits_from_raw(genre))
                    votes[vi] = int(voting or 0)
                    try:
                        ratings[vi] = float(rating or 0.0)
                    except (TypeError, ValueError):
                        ratings[vi] = 0.0
            finally:
                conn.close()
            self._years = years
            self._genre_mask = genre_mask
            self._votes = votes
            self._ratings = ratings

    # --------------------------------------------------------------- tree view
    @staticmethod
    def _public_node(node: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": node["id"],
            "title": node["title"],
            "tagline": node["tagline"],
            "level": node["level"],
            "parent_id": node["parent_id"],
            "accent": node["accent"],
            "children": list(node["children"]),
            "query_text": node["query_text"],
            "boost_genres": list(node["boost_genres"]),
            "exclude_genres": list(node["exclude_genres"]),
            "max_duration": node["max_duration"],
            "year_min": node["year_min"],
            "year_max": node["year_max"],
        }

    def get_tree(self) -> dict[str, Any]:
        return {
            "vectors_ready": bool(self.vectors_ready),
            "node_count": len(MOOD_NODES),
            "roots": [self._public_node(MOOD_NODES[rid]) for rid in MOOD_ROOTS],
            "nodes": {
                node_id: self._public_node(node)
                for node_id, node in MOOD_NODES.items()
            },
        }

    def _path_for(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        path: list[dict[str, Any]] = []
        current: dict[str, Any] | None = node
        while current is not None:
            path.append(self._public_node(current))
            parent_id = current.get("parent_id")
            current = MOOD_NODES.get(parent_id) if parent_id else None
        path.reverse()
        return path

    # --------------------------------------------------------------- hydration
    def _hydrate(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT id, title, year, poster_path, imdb_rating, imdb_voting, "
                "popularity, duration, language, genre, director, [cast], overview "
                "FROM movies WHERE id IN (" + placeholders + ")",
                ids,
            ).fetchall()
        finally:
            conn.close()
        return {int(row["id"]): row for row in rows}

    # ------------------------------------------------------------ recommend
    def recommend_for_node(
        self,
        node_id: str,
        limit: int = 18,
        variant: str = DEFAULT_VARIANT,
        max_duration: int | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        node = MOOD_NODES.get(node_id)
        if node is None:
            raise MoodNodeNotFound(f"Unknown mood node: {node_id}")
        if not self.vectors_ready or node_id not in self._vectors:
            raise MoodVectorsUnavailable(
                "Mood embeddings have not been built. Run `python build_mood_vectors.py`."
            )
        if not getattr(self.engine, "ready", False):
            raise MoodVectorsUnavailable("Recommender engine is not ready")

        variant = variant if variant in VALID_VARIANTS else DEFAULT_VARIANT
        limit = max(1, min(int(limit), 30))

        engine = self.engine
        assert (
            engine.overview is not None
            and engine.plot is not None
            and engine.v2p is not None
            and engine.durations is not None
            and engine.qm is not None
            and engine.v2m is not None
        )
        self._ensure_meta()
        assert (
            self._years is not None
            and self._genre_mask is not None
            and self._votes is not None
            and self._ratings is not None
        )

        q = self._vectors[node_id]
        n = int(engine.overview.shape[0])

        # Dual semantic similarity: overview + 50/50 plot blend where plot exists.
        s = np.asarray(engine.overview @ q, dtype=np.float32).ravel()
        np.maximum(s, 0.0, out=s)
        if engine.has_overview is not None:
            s[~engine.has_overview] = 0.0

        s_pl = np.asarray(engine.plot @ q, dtype=np.float32).ravel()
        np.maximum(s_pl, 0.0, out=s_pl)
        v2p = engine.v2p
        plot_rows_mask = (v2p >= 0) & (v2p < s_pl.shape[0])
        if bool(plot_rows_mask.any()):
            idxs = np.nonzero(plot_rows_mask)[0]
            blended = 0.5 * s_pl[v2p[idxs]] + 0.5 * s[idxs]
            s[idxs] = np.maximum(s[idxs], blended)
        del s_pl

        invalid = engine._invalid_mask
        short_mask = engine._short_mask
        if invalid is not None and short_mask is not None:
            hard = invalid | short_mask
        elif invalid is not None:
            hard = invalid.copy()
        else:
            hard = np.zeros(n, dtype=bool)
            if short_mask is not None:
                hard |= short_mask
        durations = engine.durations

        effective_max = max_duration if max_duration is not None else node.get("max_duration")
        if effective_max is not None and int(effective_max) > 0:
            hard |= durations > int(effective_max)

        genre_mask = self._genre_mask
        excl_bits = _genre_bits(node.get("exclude_genres"))
        if excl_bits:
            hard |= (genre_mask & np.uint32(excl_bits)) != 0

        if node.get("year_min") is not None:
            hard |= self._years < int(node["year_min"])
        if node.get("year_max") is not None:
            hard |= self._years > int(node["year_max"])

        votes = self._votes
        ratings = self._ratings
        if variant == "hidden_gems":
            gem_floor = ~((votes >= 500) & (ratings >= 6.5))
            floor_valid = int(np.count_nonzero(~hard & ~gem_floor))
            if floor_valid < 5:
                gem_floor = ~((votes >= 100) & (ratings >= 6.0))
                floor_valid = int(np.count_nonzero(~hard & ~gem_floor))
            if floor_valid >= 5:
                hard |= gem_floor

        # Apply quality, genre boost and variant multipliers in place so the
        # semantic similarity array remains untouched for the response.
        final_scores = s * engine.qm
        boost_bits = _genre_bits(node.get("boost_genres"))
        if boost_bits:
            final_scores[(genre_mask & np.uint32(boost_bits)) != 0] *= np.float32(
                VARIANT_BOOST_GENRES
            )
        if variant == "hidden_gems":
            gem = (votes >= 500) & (votes <= 45000) & (ratings >= 7.0)
            final_scores[gem] *= np.float32(1.20)
        elif variant == "acclaimed":
            acclaimed = (ratings >= 7.8) & (votes >= 25000)
            final_scores[acclaimed] *= np.float32(1.18)
        final_scores[hard] = -1.0

        wide_k = min(max(limit * 2, limit + 8), n)
        cand_idx = engine._top_k(final_scores, wide_k)
        cand_scores = final_scores[cand_idx]

        ids = [
            int(engine.v2m[i])
            for i, sc in zip(cand_idx, cand_scores)
            if float(sc) >= 0.0 and int(engine.v2m[i]) > 0
        ]
        lookup = self._hydrate(ids)

        items: list[dict[str, Any]] = []
        for i, sc in zip(cand_idx, cand_scores):
            if float(sc) < 0.0:
                continue
            mid = int(engine.v2m[i])
            if mid <= 0:
                continue
            row = lookup.get(mid)
            if row is None:
                continue
            col = int(i)
            item = {
                "id": row["id"],
                "title": row["title"],
                "year": row["year"],
                "genre": row["genre"],
                "director": row["director"],
                "cast": row["cast"],
                "poster_path": row["poster_path"],
                "imdb_rating": _round(row["imdb_rating"], 1),
                "imdb_voting": row["imdb_voting"],
                "overview": row["overview"],
                "duration": int(durations[col]) if durations[col] > 0 else None,
                "score": _round(float(sc)),
                "story_sim": _round(float(s[col])),
                "meta_sim": 0.0,
                "rank": len(items) + 1,
            }
            items.append(item)
            if len(items) >= limit:
                break

        timing_ms = round((time.perf_counter() - started) * 1000.0, 1)
        return {
            "node": self._public_node(node),
            "path": self._path_for(node),
            "variant": variant,
            "query_text": node["query_text"],
            "timing_ms": timing_ms,
            "items": items,
        }
