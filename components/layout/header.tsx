import Link from "next/link";
import { BackendBadge } from "@/components/backend-badge";
import { ThemeToggle } from "@/components/theme-toggle";

const navLinks = [
  { href: "/lab/text", label: "Text lab" },
  { href: "/lab/vision", label: "Vision lab" },
  { href: "/dashboard", label: "Dashboard" },
  { href: "/about", label: "About" },
] as const;

export function Header() {
  return (
    <header className="border-b">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-6 px-4">
        <Link href="/" className="font-semibold tracking-tight">
          Lumen
        </Link>
        <nav aria-label="Main" className="flex gap-4 text-sm">
          {navLinks.map((link) => (
            <Link key={link.href} href={link.href} className="hover:underline">
              {link.label}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-3">
          <BackendBadge />
          <Link href="/login" className="text-sm hover:underline">
            Sign in
          </Link>
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
