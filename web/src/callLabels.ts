/** User-facing call wording. Internal codes stay goal/wide/post/no_cross. */

const TITLES: Record<string, string> = {
  goal: "POINT",
  wide: "WIDE",
  post: "OFF THE POST",
  no_cross: "STILL IN PLAY",
  no_ball: "NO BALL",
  other: "OTHER",
  short: "TOO SHORT",
  busy: "BUSY",
};

const MEANINGS: Record<string, string> = {
  goal: "The ball crossed between the posts.",
  wide: "The ball crossed wide of the posts.",
  post: "The ball came off the post at the line.",
  no_cross: "No confirmed cross of the goal line in this clip.",
  short: "The clip was too short for a fair call.",
};

export function normalizeCall(raw: string | null | undefined): string {
  const s = (raw || "").trim().toLowerCase().replace(/-/g, "_").replace(/ /g, "_");
  if (s === "no_goal" || s === "nocross" || s === "none") return "no_cross";
  if (s === "still_in_play" || s === "in_play") return "no_cross";
  if (s === "on_post" || s === "onpost") return "post";
  if (s === "point") return "goal";
  if (s === "noball" || s === "empty" || s === "negative") return "no_ball";
  return s;
}

export function callTitle(raw: string | null | undefined): string {
  const key = normalizeCall(raw);
  if (TITLES[key]) return TITLES[key];
  const upper = (raw || "").trim().toUpperCase().replace(/_/g, " ");
  if (upper === "GOAL") return "POINT";
  if (upper === "ON POST" || upper === "POST") return "OFF THE POST";
  if (
    upper === "NO GOAL" ||
    upper === "NO CROSS" ||
    upper === "NO POINT" ||
    upper === "STILL IN PLAY"
  ) {
    return "STILL IN PLAY";
  }
  return upper || "CALL";
}

export function callMeaning(raw: string | null | undefined): string {
  const key = normalizeCall(raw);
  return MEANINGS[key] || "";
}

export const LABEL_BUTTONS = [
  { id: "goal", key: "1", title: "Point" },
  { id: "wide", key: "2", title: "Wide" },
  { id: "post", key: "3", title: "Off the post" },
  { id: "no_cross", key: "4", title: "Still in play" },
  { id: "no_ball", key: "5", title: "No ball" },
] as const;
