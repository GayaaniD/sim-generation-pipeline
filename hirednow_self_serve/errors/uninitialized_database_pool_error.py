class UninitializedDatabasePoolError(Exception):
    def __init__(
        self,
        message="The database connection pool has not been properly initialized. Please ensure setup is called.",
    ):
        self.message = message
        super().__init__(self.message)
