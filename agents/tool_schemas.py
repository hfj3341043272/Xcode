"""The parameter models used both at the API boundary and at execution."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NonEmpty = Annotated[str, Field(min_length=1)]
Positive = Annotated[int, Field(ge=1)]


class ToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReadFileArgs(ToolArgs):
    file_path: NonEmpty
    start_line: Positive = 1
    end_line: Positive | None = None

    @model_validator(mode="after")
    def check_range(self) -> ReadFileArgs:
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")
        return self


class ListFilesArgs(ToolArgs):
    pattern: NonEmpty
    path: NonEmpty = "."


class GrepSearchArgs(ToolArgs):
    pattern: NonEmpty
    path: NonEmpty = "."
    include: NonEmpty | None = None


class EditFileArgs(ToolArgs):
    file_path: NonEmpty
    old_string: NonEmpty
    new_string: str


class WriteFileArgs(ToolArgs):
    file_path: NonEmpty
    content: str


class CompactContextArgs(ToolArgs):
    reason: str = ""


class ExploreArgs(ToolArgs):
    type: Literal["explore"]
    description: NonEmpty
    prompt: NonEmpty


class ReviewDiffArgs(ToolArgs):
    path: NonEmpty | None = None
    offset: int = Field(0, ge=0, description="Use only a returned next_offset. Use source_line for file lines.")
    context_lines: int = Field(3, ge=0, le=40, description="0-40 lines around each diff hunk or requested source line.")
    source_line: Positive | None = Field(None, description="Read source near this line on the selected side.")
    side: Literal["old", "new"] = Field("new", description="Source revision to read when source_line is set.")
    definition: bool = Field(False, description="Read the enclosing Python function or class instead of a line window.")
    callers: bool = Field(False, description="Include callers and bounded cross-file attribute candidates. definition=true alone shows file-local data uses.")

    @model_validator(mode="after")
    def check_source_window(self) -> ReviewDiffArgs:
        if self.source_line is not None and (self.path is None or self.offset != 0):
            raise ValueError("source_line requires a file path and offset 0.")
        if (self.definition or self.callers) and self.source_line is None:
            raise ValueError("Definition and caller investigation require source_line.")
        return self


class VerifyFixTestsArgs(ToolArgs):
    pass
