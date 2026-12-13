import { useTranslation } from 'react-i18next'
import { useState } from 'react'
import { ChevronDown, Globe } from 'lucide-react'

type LangOption = { code: 'en' | 'ru' | 'ja'; label: string }

const LANGUAGES: LangOption[] = [
  { code: 'en', label: 'English' },
  { code: 'ru', label: 'Русский' },
  { code: 'ja', label: '日本語' },
]

export const LanguageSwitcher = (): JSX.Element => {
  const { i18n, t } = useTranslation()
  const [open, setOpen] = useState(false)
  const current = i18n.language as 'en' | 'ru' | 'ja'
  const currentLang = LANGUAGES.find((l) => l.code === current) ?? LANGUAGES[0]

  const handleSelect = (code: 'en' | 'ru' | 'ja'): void => {
    void i18n.changeLanguage(code)
    setOpen(false)
  }

  return (
    <div className="relative flex items-center gap-2">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-label={t('language.current', { defaultValue: 'Language' })}
        className="inline-flex items-center gap-2 rounded-xs border border-genba-border bg-genba-bg px-3 py-2 text-xs font-mono text-genba-ink hover:bg-genba-elevated focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-genba-accent transition-colors"
      >
        <Globe className="h-3 w-3 text-genba-ink-muted" aria-hidden="true" />
        <span className="font-semibold">{currentLang.label}</span>
        <ChevronDown className="h-3 w-3 text-genba-ink-muted transition-transform" style={{ transform: open ? 'rotate(180deg)' : 'rotate(0deg)' }} />
      </button>

      {open && (
        <div className="absolute top-full right-0 mt-2 w-48 rounded-xs border border-genba-border bg-genba-surface shadow-sm z-50 py-1.5">
          {LANGUAGES.map((lang) => (
            <button
              key={lang.code}
              type="button"
              onClick={() => handleSelect(lang.code)}
              aria-checked={lang.code === current}
              className={`flex w-full items-center gap-2.5 px-3 py-2 text-xs font-mono transition-colors ${
                lang.code === current
                  ? 'bg-genba-elevated text-genba-accent border-l-2 border-l-genba-accent pl-2.5'
                  : 'text-genba-ink hover:bg-genba-elevated/50'
              }`}
            >
              {lang.code === current && (
                <span className="h-3 w-3 rounded-full bg-genba-accent text-black flex items-center justify-center">
                  <span className="text-[9px]">✓</span>
                </span>
              )}
              <span>{lang.label}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}
