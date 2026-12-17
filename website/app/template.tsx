// Templates remount on every navigation, so the ViewTransition here gets a fresh enter and exit for each
// route change. Navigations through <Link> are React transitions, which is what activates it; browsers
// without the View Transitions API simply swap pages as before.
import { ViewTransition, type ReactNode } from "react";

export default function Template({ children }: { children: ReactNode }) {
  return (
    <ViewTransition enter="page-enter" exit="page-exit" default="none">
      {children}
    </ViewTransition>
  );
}
