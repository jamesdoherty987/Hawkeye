import type { MouseEvent, ReactNode } from "react";

export function TooltipButton({
  className,
  disabled,
  reason,
  title,
  children,
  onClick,
  onMouseDown,
}: {
  className?: string;
  disabled?: boolean;
  reason?: string;
  title?: string;
  children: ReactNode;
  onClick?: () => void;
  /** Use preventDefault to avoid stealing focus (Space won't re-click the button). */
  onMouseDown?: (e: MouseEvent<HTMLButtonElement>) => void;
}) {
  const tip = disabled ? reason || title : title;
  return (
    <button
      type="button"
      className={className}
      disabled={disabled}
      title={tip}
      aria-label={typeof children === "string" ? children : tip}
      onClick={onClick}
      onMouseDown={onMouseDown}
    >
      {children}
    </button>
  );
}
