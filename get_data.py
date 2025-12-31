import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.edge.service import Service
from selenium.webdriver.edge.options import Options
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.microsoft import EdgeChromiumDriverManager

def init_browser():
    edge_options = Options()
    edge_options.add_argument("--ignore-certificate-errors")  # 修复SSL错误
    edge_options.add_argument("--disable-blink-features=AutomationControlled")
    service = Service(EdgeChromiumDriverManager().install())
    driver = webdriver.Edge(service=service, options=edge_options)
    return driver

def scrape_weibo_comments(driver, keyword, max_scroll=3):
    driver.get(f"https://s.weibo.com/weibo?q={keyword}")
    time.sleep(3)  # 等待初始加载
    
    # 滚动加载更多内容
    for _ in range(max_scroll):
        driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)
    
    # 显式等待元素加载
    try:
        cards = WebDriverWait(driver, 10).until(
            EC.presence_of_all_elements_located((By.CSS_SELECTOR, "div.WB_feed_detail"))
        )
    except Exception as e:
        print(f"找不到微博卡片: {e}")
        return []
    
    # 提取评论
    comments = []
    for card in cards:
        try:
            content = card.find_element(By.CSS_SELECTOR, "p.txt").text
            comments.append({"keyword": keyword, "content": content})
        except:
            continue
    return comments

if __name__ == "__main__":
    driver = init_browser()
    data = scrape_weibo_comments(driver, "河南人")
    pd.DataFrame(data).to_csv("weibo_comments.csv", encoding="utf_8_sig")
    driver.quit()