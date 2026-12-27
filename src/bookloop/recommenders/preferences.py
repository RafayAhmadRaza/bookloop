"""Curated questionnaire preferences mapped to Goodbooks tag features."""

PREFERENCE_FEATURES = {
    "fantasy": [
        "fantasy",
        "adult-fantasy",
        "classic-fantasy",
        "contemporary-fantasy",
        "dark-fantasy",
        "epic-fantasy",
        "fantasy-adventure",
        "fantasy-and-sci-fi",
        "fantasy-and-science-fiction",
        "fantasy-science-fiction",
        "fantasy-romance",
        "historical-fantasy",
        "paranormal-fantasy",
        "urban-fantasy",
        "young-adult-fantasy",
    ],
    "mystery": [
        "mystery",
        "adult-mystery",
        "british-mystery",
        "classic-mystery",
        "cozy-mystery",
        "crime-and-mystery",
        "crime-mystery",
        "detective-mystery",
        "forensic-mystery",
        "historical-mystery",
        "paranormal-mystery",
    ],
    "science-fiction": [
        "science-fiction",
        "sci-fi",
        "classic-sci-fi",
        "hard-sci-fi",
        "military-science-fiction",
        "military-sci-fi",
        "science-fiction-and-fantasy",
        "science-fiction-fantasy",
        "ya-science-fiction",
    ],
    "romance": [
        "romance",
        "adult-romance",
        "contemporary-romance",
        "dark-romance",
        "fantasy-romance",
        "historical-romance",
        "paranormal-romance",
        "romantic-comedy",
        "sci-fi-romance",
        "young-adult-romance",
    ],
    "thriller": [
        "thriller",
        "action-thriller",
        "adventure-thriller",
        "conspiracy-thriller",
        "crime-thriller",
        "legal-thriller",
        "medical-thriller",
        "military-thriller",
    ],
    "horror": [
        "horror",
        "gothic-horror",
        "horror-fantasy",
        "horror-fiction",
        "horror-mystery",
        "horror-paranormal",
        "horror-supernatural",
        "horror-thriller",
    ],
    "historical-fiction": [
        "historical",
        "historical-fiction",
        "historical-fic",
        "adult-historical-fiction",
        "genre-historical-fiction",
    ],
    "adventure": [
        "adventure",
        "action-adventure",
        "adventure-fiction",
        "adventure-survival",
        "fantasy-adventure",
        "travel-adventure",
    ],
    "contemporary-fiction": [
        "contemporary",
        "contemporary-fiction",
        "contemporary-lit",
        "contemporary-literature",
        "fiction-contemporary",
    ],
    "classics": [
        "classic",
        "classic-fiction",
        "classic-lit",
        "classic-literature",
        "classic-novels",
        "american-classics",
        "childhood-classics",
    ],
    "dystopian": [
        "dystopia",
        "dystopian",
        "dystopian-fiction",
        "dystopian-future",
        "dystopian-society",
        "ya-dystopia",
        "ya-dystopian",
    ],
    "young-adult": [
        "young-adult",
        "young-adult-fiction",
        "young-adult-literature",
        "young-adult-fantasy",
        "young-adult-contemporary",
    ],
    "crime": [
        "crime",
        "crime-fiction",
        "crime-detective",
        "crime-noir",
        "crime-series",
        "crime-suspense",
    ],
    "paranormal": [
        "paranormal",
        "paranormal-fiction",
        "paranormal-supernatural",
        "paranormal-vampires",
        "paranormal-urban-fantasy",
    ],
    "biography-memoir": [
        "biography",
        "autobiography",
        "memoir-and-biography",
        "biography-and-memoir",
        "autobiography-memoir",
    ],
    "non-fiction": [
        "non-fiction",
        "general-non-fiction",
        "historical-non-fiction",
        "non-fiction-history",
        "non-fiction-science",
    ],
    "graphic-novels": [
        "graphic-novel",
        "graphic-novels",
        "comic-books-and-graphic-novels",
        "comics-and-graphic-novels",
        "graphic-novel-manga",
    ],
    "poetry": [
        "poetry",
        "epic-poetry",
        "poetry-and-plays",
        "plays-and-poetry",
    ],
    "humor": [
        "humor",
        "humorous",
        "humorous-fiction",
        "humor-satire",
        "dark-humor",
    ],
}


def resolve_preferences(
    selected_preferences: list[str],
    available_features: set[str],
) -> list[str]:
    """Expand questionnaire choices into features present in the model."""

    unknown = sorted(
        set(selected_preferences) - PREFERENCE_FEATURES.keys()
    )

    if unknown:
        raise ValueError(f"Unknown preferences: {unknown}")

    features = {
        feature
        for preference in selected_preferences
        for feature in PREFERENCE_FEATURES[preference]
        if feature in available_features
    }

    if not features:
        raise ValueError(
            "Selected preferences have no matching model features."
        )

    return sorted(features)
