
import gradio as gr
import requests
from bookloop.api.main import app as api_app


SAMPLE_RECOMMENDATIONS = [
    {
        "title": "The Hobbit",
        "authors": "J.R.R. Tolkien",
        "source": "Goodbooks",
        "score": 0.82,
        "book_id": "1",
        "cover": "https://covers.openlibrary.org/b/isbn/9780547928227-L.jpg",
    },
    {
        "title": "The Name of the Wind",
        "authors": "Patrick Rothfuss",
        "source": "Goodbooks",
        "score": 0.76,
        "book_id": "2",
        "cover": "https://covers.openlibrary.org/b/isbn/9780756404741-L.jpg",
    },
]

PREFERENCES = [
    "fantasy", "mystery", "science-fiction", "romance",
    "thriller", "horror", "historical-fiction", "adventure",
    "contemporary-fiction", "classics", "dystopian",
    "young-adult", "crime", "paranormal", "biography-memoir",
    "non-fiction", "graphic-novels", "poetry", "humor",
]


def recommendation_gallery(recommendations):
    return [
        (
            book["cover"],
            (
                f'{book["title"]}\n'
                f'{book["authors"]}\n'
                f'{book["source"]} · {book["score"]:.2f}'
            ),
        )
        for book in recommendations
    ]

def get_recommendations(user_id, top_n):
    if user_id is None or user_id <= 0:
        raise gr.Error("Please enter a valid user ID.")

    response = requests.get(
        f"http://127.0.0.1:8000/recommendations/{int(user_id)}",
        params={"top_n": int(top_n)},
        timeout=30,
    )

    if not response.ok:
        raise gr.Error(response.text)

    data = response.json()

    recommendations = []

    for book in data["recommendations"]:
        recommendations.append({
            "title": book.get("title", "Unknown title"),
            "authors": book.get("authors", "Unknown author"),
            "source": "Goodbooks",
            "score": book.get("score", 0),
            "book_id": str(book.get("id", "")),
            "cover": book.get("image_url"),
        })

    gallery = [
        (
            book["cover"],
            (
                f'{book["title"]}\n'
                f'{book["authors"]}\n'
                f'{book["source"]} · {book["score"]:.2f}'
            ),
        )
        for book in recommendations
        if book["cover"]
    ]

    return gallery, data["recommendation_id"]

def get_cold_start_recommendations(preferences, top_n):
    if not preferences:
        raise gr.Error("Please select at least one preference.")

    response = requests.post(
        "http://127.0.0.1:8000/recommendations/cold-start",
        json={
            "preferences": preferences,
            "top_n": int(top_n),
        },
        timeout=30,
    )

    if not response.ok:
        raise gr.Error(response.text)

    data = response.json()

    recommendations = []

    for book in data["recommendations"]:
        recommendations.append({
            "title": book.get("title", "Unknown title"),
            "authors": book.get("authors", "Unknown author"),
            "source": "Goodbooks",
            "score": book.get("score", 0),
            "book_id": str(book.get("book_id", book.get("id", ""))),
            "cover": book.get("image_url"),
        })

    gallery = [
        (
            book["cover"],
            (
                f'{book["title"]}\n'
                f'{book["authors"]}\n'
                f'{book["source"]} · {book["score"]:.2f}'
            ),
        )
        for book in recommendations
        if book["cover"]
    ]

    return gallery, data["recommendation_id"]


def upload_storygraph_recommendations(user_id, file_path, top_n):
    if not user_id or not user_id.strip():
        raise gr.Error("Please enter your StoryGraph user ID.")

    if not file_path:
        raise gr.Error("Please upload your StoryGraph CSV.")

    with open(file_path, "rb") as csv_file:
        response = requests.post(
            "http://127.0.0.1:8000/recommendations/storygraph/upload",
            data={
                "user_id": user_id.strip(),
                "top_n": int(top_n),
            },
            files={
                "file": (file_path.rsplit("/", 1)[-1], csv_file, "text/csv"),
            },
            timeout=120,
        )

    if not response.ok:
        raise gr.Error(response.text)

    data = response.json()

    if "recommendation_id" not in data:
        raise gr.Error(f"Unexpected API response: {data}")

    recommendations = []

    for book in data["recommendations"]:
        recommendations.append({
            "title": book.get("title", "Unknown title"),
            "authors": book.get("authors", "Unknown author"),
            "source": book.get("source", "Goodbooks"),
            "score": book.get("score", 0),
            "book_id": str(
                book.get("private_book_id")
                or book.get("book_id")
                or book.get("id", "")
            ),
            "cover": book.get("image_url"),
        })

    gallery = [
        (
            book["cover"],
            (
                f'{book["title"]}\n'
                f'{book["authors"]}\n'
                f'{book["source"]} · {book["score"]:.2f}'
            ),
        )
        for book in recommendations
        if book["cover"]
    ]

    return gallery, data["recommendation_id"]

def get_library(user_id):
    if user_id is None or user_id <= 0:
        raise gr.Error("Please enter a valid user ID.")

    response = requests.get(
        f"http://127.0.0.1:8000/reading-history/{int(user_id)}",
        timeout=30,
    )

    if not response.ok:
        raise gr.Error(response.text)

    data = response.json()

    return [
        [
            entry["book_id"],
            entry["status"],
            entry.get("started_at") or "",
            entry.get("finished_at") or "",
        ]
        for entry in data["history"]
    ]


def save_library_entry(user_id, book_id, status, started_at, finished_at):
    if user_id is None or user_id <= 0:
        raise gr.Error("Please enter a valid user ID.")

    if not book_id or not book_id.strip():
        raise gr.Error("Please enter a book ID.")

    payload = {
        "book_id": book_id.strip(),
        "status": status,
        "started_at": started_at.strip() or None if started_at else None,
        "finished_at": finished_at.strip() or None if finished_at else None,
    }

    response = requests.post(
        f"http://127.0.0.1:8000/reading-history/{int(user_id)}",
        json=payload,
        timeout=30,
    )

    if not response.ok:
        raise gr.Error(response.text)

    return get_library(user_id)


def delete_library_entry(user_id, book_id):
    if user_id is None or user_id <= 0:
        raise gr.Error("Please enter a valid user ID.")

    if not book_id or not book_id.strip():
        raise gr.Error("Please enter a book ID to delete.")

    response = requests.delete(
        f"http://127.0.0.1:8000/reading-history/{int(user_id)}/{book_id.strip()}",
        timeout=30,
    )

    if not response.ok:
        raise gr.Error(response.text)

    return get_library(user_id)


def build_app():
    with gr.Blocks(
        title="BookLoop",
        theme=gr.themes.Soft(
            primary_hue="stone",
            secondary_hue="stone",
            neutral_hue="slate",
        ),
        css="""
        .gradio-container {
            max-width: 1200px !important;
        }

        h1 {
            font-family: Georgia, serif !important;
            font-weight: 500 !important;
            letter-spacing: -1px;
        }

        """
    ) as app:

        gr.Markdown("# BookLoop")

        with gr.Tabs():

            with gr.Tab("Discover"):
                with gr.Row():
                    user_id = gr.Number(
                        label="User ID",
                        precision=0,
                    )
                    top_n = gr.Slider(
                        1, 100,
                        value=10,
                        step=1,
                        label="Number of books",
                    )

                recommend_button = gr.Button("Recommend", variant="primary")

                recommendation_id = gr.State()

                recommendations = gr.Gallery(
                    label="Recommendations",
                    columns=4,
                    height=480,
                    object_fit="contain",
                    show_label=False,
                    allow_preview=True,
                )

                recommend_button.click(
                    fn=get_recommendations,
                    inputs=[user_id, top_n],
                    outputs=[recommendations, recommendation_id],
                )

            with gr.Tab("Cold Start"):
                gr.Markdown("### Choose what you like")

                preferences = gr.CheckboxGroup(
                    choices=PREFERENCES,
                    label="Genres and categories",
                )

                cold_top_n = gr.Slider(
                    1, 100,
                    value=10,
                    step=1,
                    label="Number of books",
                )

                cold_button = gr.Button("Find books", variant="primary")

                cold_recommendation_id = gr.State()

                cold_gallery = gr.Gallery(
                    columns=4,
                    height=480,
                    object_fit="contain",
                    show_label=False,
                    allow_preview=True,
                )

                cold_button.click(
                    fn=get_cold_start_recommendations,
                    inputs=[preferences, cold_top_n],
                    outputs=[cold_gallery, cold_recommendation_id],
                )
                
            with gr.Tab("StoryGraph"):
                gr.Markdown("### Import your reading history")

                story_user_id = gr.Textbox(
                    label="User ID",
                    placeholder="Enter your StoryGraph user ID",
                )

                story_file = gr.File(
                    label="StoryGraph CSV",
                    file_types=[".csv"],
                    type="filepath",
                )

                story_top_n = gr.Slider(
                    1, 100,
                    value=10,
                    step=1,
                    label="Number of books",
                )

                story_button = gr.Button(
                    "Import and recommend",
                    variant="primary",
                )

                story_recommendation_id = gr.State()

                story_gallery = gr.Gallery(
                    columns=4,
                    height=480,
                    object_fit="contain",
                    show_label=False,
                    allow_preview=True,
                )

                story_button.click(
                    fn=upload_storygraph_recommendations,
                    inputs=[story_user_id, story_file, story_top_n],
                    outputs=[story_gallery, story_recommendation_id],
                )
                
            with gr.Tab("My Library"):
                gr.Markdown("### Your personal reading history")

                library_user_id = gr.Number(
                    label="User ID",
                    precision=0,
                )

                load_library_button = gr.Button("Load Library")

                library_table = gr.Dataframe(
                    headers=["Book ID", "Status", "Started At", "Finished At"],
                    datatype=["str", "str", "str", "str"],
                    interactive=False,
                    wrap=True,
                )

                load_library_button.click(
                    fn=get_library,
                    inputs=[library_user_id],
                    outputs=[library_table],
                )

                gr.Markdown("### Add or update a book")

                library_book_id = gr.Textbox(
                    label="Book ID",
                    placeholder="Enter a Goodbooks or private StoryGraph book ID",
                )

                library_status = gr.Radio(
                    choices=[
                        ("Read", "read"),
                        ("Currently Reading", "currently_reading"),
                    ],
                    label="Reading Status",
                    value="currently_reading",
                )

                library_started_at = gr.Textbox(
                    label="Started At",
                    placeholder="YYYY-MM-DD (optional)",
                )

                library_finished_at = gr.Textbox(
                    label="Finished At",
                    placeholder="YYYY-MM-DD (optional)",
                )

                save_library_button = gr.Button("Save Book", variant="primary")

                save_library_button.click(
                    fn=save_library_entry,
                    inputs=[
                        library_user_id,
                        library_book_id,
                        library_status,
                        library_started_at,
                        library_finished_at,
                    ],
                    outputs=[library_table],
                )

                gr.Markdown("### Remove a book")

                delete_book_id = gr.Textbox(
                    label="Book ID to remove",
                )

                delete_library_button = gr.Button("Delete Book", variant="stop")

                delete_library_button.click(
                    fn=delete_library_entry,
                    inputs=[library_user_id, delete_book_id],
                    outputs=[library_table],
                )
    return app


from bookloop.api.main import app as api_app

app = gr.mount_gradio_app(api_app, build_app(), path="/")