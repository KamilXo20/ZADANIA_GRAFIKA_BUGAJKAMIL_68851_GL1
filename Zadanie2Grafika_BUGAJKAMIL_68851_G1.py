import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests


def wczytaj_zdjecie_z_url(url):
    headers = {"User-Agent": "Mozilla/5.0 (ZadanieStudenckie/1.0)"}
    odpowiedz = requests.get(url, headers=headers)
    odpowiedz.raise_for_status()

    tablica_bajtow = np.asarray(bytearray(odpowiedz.content), dtype=np.uint8)
    obraz_bgr = cv2.imdecode(tablica_bajtow, cv2.IMREAD_COLOR)

    if obraz_bgr is None:
        raise ValueError("Nie udało się zdekodować zdjęcia z podanego URL.")

    return cv2.cvtColor(obraz_bgr, cv2.COLOR_BGR2RGB)


def wyswietl_histogramy(obraz_rgb):
    szary = cv2.cvtColor(obraz_rgb, cv2.COLOR_RGB2GRAY)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4))

    axs[0].imshow(obraz_rgb)
    axs[0].set_title("Wczytane zdjęcie")
    axs[0].axis("off")

    hist_caly = cv2.calcHist([szary], [0], None, [256], [0, 256])
    axs[1].plot(hist_caly, color="black")
    axs[1].fill_between(range(256), hist_caly.flatten(), color="gray", alpha=0.4)
    axs[1].set_title("Histogram ogólny (jasność)")
    axs[1].set_xlim([0, 256])
    axs[1].set_xlabel("Wartość piksela (0 = czerń, 255 = biel)")
    axs[1].set_ylabel("Liczba pikseli")

    kolory = ("red", "green", "blue")
    nazwy = ("Kanał R (Czerwony)", "Kanał G (Zielony)", "Kanał B (Niebieski)")
    for i, (kolor, nazwa) in enumerate(zip(kolory, nazwy)):
        hist_kanal = cv2.calcHist([obraz_rgb], [i], None, [256], [0, 256])
        axs[2].plot(hist_kanal, color=kolor, label=nazwa)

    axs[2].set_title("Histogram kanałów RGB")
    axs[2].set_xlim([0, 256])
    axs[2].set_xlabel("Wartość piksela (0 - 255)")
    axs[2].legend()

    plt.tight_layout()
    plt.show()


def ocen_jakosc_zdjecia(obraz_rgb):
    szary = cv2.cvtColor(obraz_rgb, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([szary], [0], None, [256], [0, 256]).flatten()
    liczba_pikseli = szary.size

    procent_cieni = (np.sum(hist[:6]) / liczba_pikseli) * 100
    procent_swiatel = (np.sum(hist[250:]) / liczba_pikseli) * 100

    srednia_jasnosc = np.mean(szary)
    kontrast_std = np.std(szary)

    p1, p99 = np.percentile(szary, [1, 99])
    rozpietosc_tonalna = p99 - p1

    srednie_rgb = np.mean(obraz_rgb, axis=(0, 1))
    roznica_kanalow = np.max(srednie_rgb) - np.min(srednie_rgb)

    print("=== RAPORT ANALIZY HISTOGRAMU ===")
    print(
        f"- Średnia jasność (0-255): {srednia_jasnosc:.1f} (optymalnie: 90–165)"
    )
    print(f"- Kontrast (odchylenie std.): {kontrast_std:.1f} (optymalnie: > 45)")
    print(
        f"- Rozpiętość tonalna (P1-P99): {rozpietosc_tonalna:.0f}/255 (optymalnie: > 180)"
    )
    print(
        f"- Utrata detali w cieniach (0-5): {procent_cieni:.2f}% (próg błędu: > 5%)"
    )
    print(
        f"- Prześwietlenia w światłach (250-255): {procent_swiatel:.2f}% (próg błędu: > 5%)"
    )
    print(f"- Maksymalna różnica między kanałami RGB: {roznica_kanalow:.1f}")
    print("\n--- DIAGNOZA I OCENA ---")

    punkty = 100
    uwagi = []

    if procent_cieni > 5.0 or srednia_jasnosc < 75:
        punkty -= 25
        uwagi.append(
            "Zdjęcie jest niedoświetlone (zbyt dużo pikseli skupionych po lewej stronie histogramu, utrata detali w cieniach)."
        )
    if procent_swiatel > 5.0 or srednia_jasnosc > 185:
        punkty -= 25
        uwagi.append(
            "Zdjęcie jest prześwietlone (wykres 'obcięty' po prawej stronie, wypalone światła)."
        )

    if kontrast_std < 40 or rozpietosc_tonalna < 150:
        punkty -= 25
        uwagi.append(
            "Niski kontrast / 'płaski' obraz (histogram wąski, skupiony głównie w tonach średnich bez głębokich czerni i bieli)."
        )

    if roznica_kanalow > 45:
        punkty -= 15
        uwagi.append(
            "Wyraźna dominanta kolorystyczna (jeden z kanałów RGB jest mocno przesunięty względem pozostałych)."
        )

    if not uwagi:
        uwagi.append(
            "Poprawna ekspozycja i pełna rozpiętość tonalna — histogram dobrze rozłożony na całej szerokości wykresu bez obcięć na krawędziach."
        )

    punkty = max(0, punkty)
    for u in uwagi:
        print(f"* {u}")
    print(f"\nKońcowa ocena jakości ekspozycji: {punkty}/100 pkt")


url_zdjecia = "https://upload.wikimedia.org/wikipedia/commons/3/3a/Cat03.jpg"

obraz = wczytaj_zdjecie_z_url(url_zdjecia)
wyswietl_histogramy(obraz)
ocen_jakosc_zdjecia(obraz)
