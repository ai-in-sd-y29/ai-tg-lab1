"""Пересечение прав компонента и обнаруженных возможностей MCP."""

from app.lab2_models import AgentError, ScheduleResult, WeatherResult, WeekResult
from app.lab3_models import EmptyFacts, KnowledgeFacts, ScheduleFacts, WeatherFacts
from app.materials import MaterialsResult
from app.tracing import span

TOOLS = {
    "schedule": frozenset({"get_schedule", "add_reminder"}),
    "knowledge": frozenset({"search_materials"}),
    "lifestyle": frozenset({"get_weather"}),
}
RESOURCES = {
    "schedule": frozenset({"schedule://current-week"}),
    "knowledge": frozenset({"materials://catalog"}),
}


class ScopedTools:
    def __init__(self, gateway, component, *, read_only=False, may_prepare=None):
        self.gateway = gateway
        self.component = component
        self.allowed = TOOLS.get(component, frozenset())
        if read_only:
            self.allowed = self.allowed - {"add_reminder"}
        self.may_prepare = may_prepare
        self.used_tools = []
        self.facts = EmptyFacts()

    def schemas(self):
        schemas = []
        for schema in self.gateway.schemas():
            function = schema["function"]
            if function["name"] not in self.allowed:
                continue
            if function["name"] == "get_weather":
                # Координаты добавляет приложение из подтверждённого города.
                properties = function["parameters"].get("properties", {})
                parameters = {
                    **function["parameters"],
                    "properties": {
                        key: value for key, value in properties.items() if key != "location"
                    },
                }
                parameters.pop("$defs", None)
                schema = {**schema, "function": {**function, "parameters": parameters}}
            schemas.append(schema)
        return schemas

    def _require_tool(self, name):
        if name not in self.allowed or name not in self.gateway.tools:
            with span(self.component, "policy") as stage:
                stage.update(status="denied", error_code="policy_denied")
            raise AgentError("unknown_tool")

    def validate(self, name, args):
        self._require_tool(name)
        if isinstance(args, dict) and "location" in args:
            raise AgentError("invalid_arguments")
        self.gateway.validate(name, args)
        if name == "add_reminder" and (not self.may_prepare or not self.may_prepare(args)):
            raise AgentError("invalid_arguments")

    async def call(self, name, args, action_id=None):
        await self.gateway.refresh()
        self._require_tool(name)
        if name == "add_reminder" and not action_id:
            raise AgentError("confirmation_required")
        with span(self.component, "mcp_call", tool_name=name):
            self.used_tools.append(name)
            data = await self.gateway.call(name, args, action_id)
            if name == "get_schedule":
                self.facts = ScheduleFacts(
                    schedule=ScheduleResult.model_validate(data, strict=True)
                )
            elif name == "get_weather":
                self.facts = WeatherFacts(weather=WeatherResult.model_validate(data, strict=True))
            elif name == "search_materials":
                self.facts = KnowledgeFacts(
                    materials=MaterialsResult.model_validate(data, strict=True)
                )
            return data

    async def read(self, uri):
        await self.gateway.refresh()
        if uri not in RESOURCES.get(self.component, ()) or uri not in self.gateway.resources:
            with span(self.component, "policy") as stage:
                stage.update(status="denied", error_code="policy_denied")
            raise AgentError("unknown_resource")
        with span(self.component, "mcp_read"):
            value = await self.gateway.read(uri)
            if uri == "schedule://current-week":
                self.facts = ScheduleFacts(
                    schedule=WeekResult.model_validate_json(value, strict=True)
                )
            return value
