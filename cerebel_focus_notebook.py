import marimo

__generated_with = "0.10.0"
app = marimo.App(width="full", app_title="CerebelFocus")


@app.cell
def _():
    import marimo as mo
    from cerebel_focus_app import CerebelFocusWidget

    widget = mo.ui.anywidget(CerebelFocusWidget())
    widget
    return (widget,)


if __name__ == "__main__":
    app.run()
