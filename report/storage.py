"""Store completed PDFs using the gateway's existing MinIO connection."""


class ReportStore:
    def __init__(self, store):
        self.store = store

    async def upload(self, pdf: bytes, filename: str) -> str:
        return await self.store.upload_file(pdf, prefix="reports", suffix="pdf", content_type="application/pdf",
                                            filename=filename)
