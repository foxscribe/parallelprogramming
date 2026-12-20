#include "Bank.h"


Bank::Bank(const Money cash)
    : m_cash(cash) {
    if (cash < 0)
        throw std::out_of_range("Initial cash cannot be negative");
}

AccountId Bank::OpenAccount() {
    std::lock_guard lock(m_mutex);
    ++m_operationsCount;

    if (m_nextAccountId == 0)
        throw BankOperationError("Account ID overflow");

    const AccountId id = m_nextAccountId;

    m_accounts.emplace(id, 0);

    if (id == std::numeric_limits<AccountId>::max())
        m_nextAccountId = 0;
    else
        ++m_nextAccountId;

    return id;
}

Money Bank::CloseAccount(const AccountId account) {
    std::lock_guard lock(m_mutex);
    ++m_operationsCount;

    auto it = m_accounts.find(account);

    if (it == m_accounts.end())
        throw BankOperationError("Account does not exist");

    const Money balance = it->second;

    if (balance > std::numeric_limits<Money>::max() - m_cash)
        throw BankOperationError("Cash overflow");

    m_cash += balance;
    m_accounts.erase(it);

    return balance;
}

void Bank::DepositMoney(const AccountId account, const Money amount) {
    std::lock_guard lock(m_mutex);
    ++m_operationsCount;

    if (amount < 0)
        throw std::out_of_range("Negative deposit");

    auto it = m_accounts.find(account);

    if (it == m_accounts.end())
        throw BankOperationError("Account does not exist");

    if (m_cash < amount)
        throw BankOperationError("Not enough cash");

    if (amount > std::numeric_limits<Money>::max() - it->second)
        throw BankOperationError("Account balance overflow");

    it->second += amount;
    m_cash -= amount;
}

void Bank::WithdrawMoney(const AccountId account, const Money amount) {
    std::lock_guard lock(m_mutex);
    ++m_operationsCount;

    if (amount < 0)
        throw std::out_of_range("Negative withdrawal");

    const auto it = m_accounts.find(account);

    if (it == m_accounts.end())
        throw BankOperationError("Account does not exist");

    if (it->second < amount)
        throw BankOperationError("Not enough money");

    if (amount > std::numeric_limits<Money>::max() - m_cash)
        throw BankOperationError("Cash overflow");

    it->second -= amount;
    m_cash += amount;
}

bool Bank::TryWithdrawMoney(const AccountId account, const Money amount) {
    std::lock_guard lock(m_mutex);
    ++m_operationsCount;

    if (amount < 0)
        throw std::out_of_range("Negative withdrawal");

    const auto it = m_accounts.find(account);

    if (it == m_accounts.end())
        throw BankOperationError("Account does not exist");

    if (it->second < amount)
        return false;

    if (amount > std::numeric_limits<Money>::max() - m_cash)
        throw BankOperationError("Cash overflow");

    it->second -= amount;
    m_cash += amount;

    return true;
}

Money Bank::GetAccountBalance(const AccountId account) const {
    std::lock_guard lock(m_mutex);

    this->m_operationsCount.fetch_add(1);

    const auto it = m_accounts.find(account);

    if (it == m_accounts.end())
        throw BankOperationError("Account does not exist");

    return it->second;
}

Money Bank::GetCash() const {
    std::lock_guard lock(m_mutex);
    ++this->m_operationsCount;
    return m_cash;
}

unsigned long long Bank::GetOperationsCount() const {
    return m_operationsCount.load(std::memory_order_relaxed);
}
